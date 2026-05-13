"""
AstrBot 图像生成插件主模块

"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from collections.abc import Coroutine
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain, filter
from astrbot.api.star import Context, Star
from astrbot.core.config.astrbot_config import AstrBotConfig
from astrbot.core.star.star_tools import StarTools

from .core.config_manager import ConfigManager
from .core.generator import ImageGenerator
from .core.image_processor import ImageProcessor
from .core.llm_tool import ImageGenerationTool, adjust_tool_parameters
from .core.safety_auditor import SafetyAuditor
from .core.task_manager import TaskManager
from .core.types import GenerationRequest, ImageCapability, ImageData
from .core.usage_manager import UsageManager
from .core.utils import mask_sensitive, validate_aspect_ratio, validate_resolution


class ImageGenerationPlugin(Star):
    """图像生成插件主类"""

    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.context = context

        # 数据目录配置
        self.data_dir = StarTools.get_data_dir()
        self.cache_dir = self.data_dir / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # 初始化配置管理器
        self.config_manager = ConfigManager(config)

        # 初始化使用数据管理器
        self.usage_manager = UsageManager(
            str(self.data_dir), self.config_manager.usage_settings
        )

        # 初始化图片处理器
        self.image_processor = ImageProcessor(
            str(self.cache_dir),
            self.config_manager.usage_settings.max_image_size_mb,
            self.config_manager.cache_settings.max_cache_count,
        )

        # 初始化任务管理器
        self.task_manager = TaskManager()

        # 初始化安全审核器
        self.safety_auditor = SafetyAuditor(self.context, self.config_manager)

        # 初始化生成器
        self.generator: ImageGenerator | None = None
        self.semaphore: asyncio.Semaphore | None = None

        # 自拍任务去重与冷却
        # 防止 LLM 在同一轮对话里连续多次调用自拍生图
        self._persona_active_sessions: set[str] = set()
        self._persona_last_start_ts: dict[str, float] = {}
        self._persona_cooldown_seconds: float = 60.0

    # ---------------------- 生命周期 ----------------------

    async def initialize(self):
        """插件加载时调用"""
        if self.config_manager.adapter_config:
            self.generator = ImageGenerator(self.config_manager.adapter_config)
            self.semaphore = asyncio.Semaphore(self.config_manager.max_concurrent_tasks)
        else:
            logger.error("[ImageGen] 适配器配置加载失败，插件未初始化")

        # 注册 LLM 工具
        if self.config_manager.enable_llm_tool and self.generator:
            tool = ImageGenerationTool(plugin=self)
            self._adjust_tool_parameters(tool)
            self.context.add_llm_tools(tool)
            logger.info("[ImageGen] 已注册图像生成工具")

        # 配置定时任务
        self._setup_tasks()

        # 执行启动任务（在后台异步执行）
        self.task_manager.create_task(self.task_manager.run_startup_tasks())

        logger.info(
            f"[ImageGen] 插件加载完成，模型: {self.config_manager.adapter_config.model if self.config_manager.adapter_config else '未知'}"
        )

    async def terminate(self):
        """插件卸载时调用"""
        try:
            if self.generator:
                await self.generator.close()
            await self.task_manager.cancel_all()
            logger.info("[ImageGen] 插件已卸载")
        except Exception as exc:
            logger.error(f"[ImageGen] 卸载清理出错: {exc}")

    # ---------------------- 内部工具 ----------------------


    def _stop_event_safely(self, event: AstrMessageEvent) -> None:
        """安全地阻止事件继续进入后续 LLM / 其他处理器。"""
        try:
            if hasattr(event, "stop_event"):
                event.stop_event()
        except Exception as e:
            logger.debug(f"[ImageGen] stop_event 调用失败: {e}")

    async def send_random_progress_message(
        self,
        event: AstrMessageEvent,
        *,
        persona: bool = False,
        has_images: bool = False,
    ) -> None:
        """发送随机等待提示。"""
        try:
            if persona:
                messages = [
                    "好呀，我先去准备一张照片给你看～",
                    "嗯嗯，我这就去准备一下，稍等我一下～",
                    "收到啦，我马上给你准备一张照片～",
                    "好哒，我先去整理一下照片，很快就好～",
                    "可以呀，我现在就去准备给你看～",
                    "我去换个合适的样子拍一张，稍等一下～",
                    "好呀，我只准备一张照片，稍等我一下～",
                    "嗯嗯，我马上去拍一张给你看～",
                ]
            elif has_images:
                messages = [
                    "收到参考图啦，我先帮你处理一下～",
                    "好，我会参考这张图来生成，稍等一下～",
                    "图片我看到了，我现在开始处理～",
                    "我先根据参考图准备一下，很快就好～",
                    "收到，我会尽量保留参考图里的特征～",
                    "参考图收到啦，我马上开始生成～",
                    "好呀，我会参考这张图来做～",
                ]
            else:
                messages = [
                    "收到啦，我先去准备图片，稍等一下～",
                    "好，我现在开始生成图片～",
                    "明白啦，我马上帮你画出来～",
                    "我先去处理一下图片，很快就好～",
                    "收到，我这就开始准备～",
                    "好呀，稍等我一下，我去生成图片～",
                    "可以，我马上帮你生成～",
                    "没问题，我先去准备一下图～",
                ]

            await self.context.send_message(
                event.unified_msg_origin,
                MessageChain().message(random.choice(messages)),
            )
        except Exception as e:
            logger.debug(f"[ImageGen] 发送随机等待提示失败: {e}")

    def _setup_tasks(self) -> None:
        """配置并启动定时任务。"""
        # 1. 缓存清理任务
        self.task_manager.start_loop_task(
            name="cache_cleanup",
            coro_func=self.image_processor.cleanup_cache,
            interval_seconds=self.config_manager.cache_settings.cleanup_interval_hours
            * 3600,
            run_immediately=True,
        )

        # 2. Jimeng2API 自动领积分任务
        self._setup_jimeng_token_task()

    def _setup_jimeng_token_task(self) -> None:
        """配置即梦自动领积分任务。

        该任务会：
        1. 在插件启动时执行一次（通过启动任务）
        2. 每天日期变更时自动执行（通过每日任务）

        注意：只要配置中包含即梦渠道，就会启用该任务，
        无论当前使用的是哪个渠道。
        """
        from .adapter.jimeng2api_adapter import Jimeng2APIAdapter
        from .core.types import AdapterType

        # 检查配置中是否包含即梦渠道（而非检查当前适配器）
        jimeng_config = self.config_manager.get_provider_config(AdapterType.JIMENG2API)
        if not jimeng_config:
            return

        # 创建专门用于任务的即梦适配器实例
        jimeng_adapter = Jimeng2APIAdapter(jimeng_config)

        # 1. 注册为启动任务，插件启动时执行一次
        self.task_manager.register_startup_task(
            name="jimeng_token_receive",
            coro_func=jimeng_adapter.receive_token,
        )

        # 2. 注册为每日任务，日期变更时执行
        self.task_manager.start_daily_task(
            name="jimeng_token_receive",
            coro_func=jimeng_adapter.receive_token,
            check_interval_seconds=300,  # 每5分钟检查一次日期变更
            run_immediately=False,  # 启动任务已处理，无需重复执行
        )
        logger.info("[ImageGen] 已配置即梦2API自动领积分任务（启动时+每日）")

    def _adjust_tool_parameters(self, tool: ImageGenerationTool) -> None:
        """根据适配器能力动态调整工具参数。"""
        if not self.generator or not self.generator.adapter:
            return
        capabilities = self.generator.adapter.get_capabilities()
        adjust_tool_parameters(tool, capabilities)

    def create_background_task(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task:
        """创建后台任务并添加到管理器中。"""
        return self.task_manager.create_task(coro)

    # ---------------------- 核心生图逻辑 ----------------------

    async def _generate_and_send_image_async(
        self,
        prompt: str,
        unified_msg_origin: str,
        images_data: list[tuple[bytes, str]] | None = None,
        aspect_ratio: str = "1:1",
        resolution: str = "1K",
        task_id: str | None = None,
        retry_on_failure: bool = True,
    ) -> None:
        """异步生成图片并发送。"""
        if not self.generator or not self.generator.adapter:
            return
    
        capabilities = self.generator.adapter.get_capabilities()
    
        # 检查并清理不支持的参数
        if not (capabilities & ImageCapability.IMAGE_TO_IMAGE) and images_data:
            logger.warning(
                f"[ImageGen] 当前适配器不支持参考图，已忽略 {len(images_data)} 张图片"
            )
            images_data = None
    
        if not (capabilities & ImageCapability.ASPECT_RATIO) and aspect_ratio != "自动":
            logger.info(
                f"[ImageGen] 当前适配器不支持指定比例，已忽略参数: {aspect_ratio}"
            )
            aspect_ratio = "自动"
    
        if not (capabilities & ImageCapability.RESOLUTION) and resolution != "1K":
            logger.info(
                f"[ImageGen] 当前适配器不支持指定分辨率，已忽略参数: {resolution}"
            )
            resolution = "1K"
    
        if not task_id:
            task_id = hashlib.md5(
                f"{time.time()}{unified_msg_origin}".encode()
            ).hexdigest()[:8]
    
        final_ar = validate_aspect_ratio(aspect_ratio) or None
        if final_ar == "自动":
            final_ar = None
        final_res = validate_resolution(resolution)
    
        images: list[ImageData] = []
        if images_data:
            for data, mime in images_data:
                images.append(ImageData(data=data, mime_type=mime))
    
        # 使用信号量控制并发
        if self.semaphore is None:
            await self._do_generate_and_send(
                prompt,
                unified_msg_origin,
                images,
                final_ar,
                final_res,
                task_id,
                retry_on_failure,
            )
            return
    
        async with self.semaphore:
            await self._do_generate_and_send(
                prompt,
                unified_msg_origin,
                images,
                final_ar,
                final_res,
                task_id,
                retry_on_failure,
            )

    async def _do_generate_and_send(
        self,
        prompt: str,
        unified_msg_origin: str,
        images: list[ImageData],
        aspect_ratio: str | None,
        resolution: str | None,
        task_id: str,
        retry_on_failure: bool = True,
    ) -> None:
        """执行生成逻辑并发送结果。"""
        start_time = time.time()
        if not self.generator:
            logger.warning("[ImageGen] 生成器未初始化，跳过生成请求")
            return
    
        result = await self.generator.generate(
            GenerationRequest(
                prompt=prompt,
                images=images,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                task_id=task_id,
                disable_retry=not retry_on_failure,
            )
        )
        end_time = time.time()
        duration = end_time - start_time
    
        if result.error:
            logger.error(
                f"[ImageGen] 任务 {task_id} 生成失败，耗时: {duration:.2f}s, 错误: {result.error}"
            )
            await self.context.send_message(
                unified_msg_origin,
                MessageChain().message(f"❌ 生成失败: {result.error}"),
            )
            return
    
        logger.info(
            f"[ImageGen] 任务 {task_id} 生成成功，耗时: {duration:.2f}s, 图片数量: {len(result.images) if result.images else 0}"
        )
    
        if not result.images:
            return
    
        # 默认只发送第一张，避免某些接口一次返回多张造成误解
        if len(result.images) > 1:
            logger.info(
                f"[ImageGen] 任务 {task_id} 返回了 {len(result.images)} 张图片，仅发送第一张"
            )
            result.images = result.images[:1]
    
        generated_file_paths: list[str] = []
        for img_bytes in result.images:
            file_path = self.image_processor.save_generated_image(task_id, img_bytes)
            if file_path:
                generated_file_paths.append(file_path)
    
        if not generated_file_paths:
            logger.warning(f"[ImageGen] 任务 {task_id} 未能保存任何生成图片")
            return
    
        # 生图后图片审核
        image_allowed, image_reason = await self.safety_auditor.audit_generated_images(
            prompt=prompt,
            image_paths=generated_file_paths,
            unified_msg_origin=unified_msg_origin,
        )
        if not image_allowed:
            logger.warning(f"[ImageGen] 任务 {task_id} 图片审核未通过: {image_reason}")
            await self.context.send_message(
                unified_msg_origin,
                MessageChain().message(f"❌ 图片内容审核未通过: {image_reason}"),
            )
            return
    
        # 记录使用次数
        self.usage_manager.record_usage(unified_msg_origin)
    
        chain = MessageChain()
        for file_path in generated_file_paths:
            chain.file_image(file_path)
    
        info_parts = []
        if self.config_manager.show_generation_info:
            info_parts.append(
                f"✨ 生成成功！\n📊 耗时: {duration:.2f}s\n🖼️ 数量: {len(generated_file_paths)}张"
            )
    
        if self.config_manager.show_model_info and self.config_manager.adapter_config:
            info_parts.append(
                f"🤖 模型: {self.config_manager.adapter_config.name}/{self.config_manager.adapter_config.model}"
            )
    
        if self.usage_manager.is_daily_limit_enabled():
            count = self.usage_manager.get_usage_count(unified_msg_origin)
            info_parts.append(
                f"📅 今日用量: {count}/{self.usage_manager.get_daily_limit()}"
            )
    
        if info_parts:
            chain.message("\n" + "\n".join(info_parts))
    
        await self.context.send_message(unified_msg_origin, chain)

    # ---------------------- 指令处理 ----------------------


    @filter.event_message_type(filter.EventMessageType.ALL)
    async def persona_fast_path_message(self, event: AstrMessageEvent):
        """LLM 前置自拍快速通道。

        用户自然语言说“看看你 / 你换这身 / 发张自拍”等时，
        不等 LLM Tool 判断，插件直接启动自拍任务。
        """
        if not self.config_manager.persona_settings.enable_persona_mode:
            return

        if not self.generator or not self.generator.adapter:
            return

        text = str(event.message_str or "").strip()
        if not text:
            return

        command_prefixes = (
            "/生图",
            "/自拍",
            "/自拍形象图",
            "/预设",
            "/生图模型",
        )
        if text.startswith(command_prefixes):
            return

        if not self._looks_like_persona_photo_request(text):
            return

        capabilities = self.generator.adapter.get_capabilities()
        if not (capabilities & ImageCapability.IMAGE_TO_IMAGE):
            return

        session_key = str(event.unified_msg_origin)

        if session_key in self._persona_active_sessions:
            await self.context.send_message(
                event.unified_msg_origin,
                MessageChain().message("📸 我已经在准备自拍啦，稍等一下就好～"),
            )
            self._stop_event_safely(event)
            return

        now = time.time()
        last_ts = self._persona_last_start_ts.get(session_key, 0)
        remaining = int(self._persona_cooldown_seconds - (now - last_ts))
        if remaining > 0:
            await self.context.send_message(
                event.unified_msg_origin,
                MessageChain().message(
                    f"📸 刚刚已经在准备自拍啦，请稍等 {remaining} 秒再试～"
                ),
            )
            self._stop_event_safely(event)
            return

        check_result = self.usage_manager.check_rate_limit(event.unified_msg_origin)
        if isinstance(check_result, str):
            if check_result:
                await self.context.send_message(
                    event.unified_msg_origin,
                    MessageChain().message(check_result),
                )
            self._stop_event_safely(event)
            return

        await self.send_random_progress_message(event, persona=True)

        extra_reference_images: list[tuple[bytes, str]] = []
        try:
            extra_reference_images = await self.image_processor.fetch_images_from_event(
                event
            )
        except Exception as e:
            logger.debug(f"[ImageGen] 自拍快速通道提取参考图失败: {e}")

        msg = await self._start_persona_photo_task(
            event=event,
            extra_request=text,
            aspect_ratio=self.config_manager.default_aspect_ratio,
            resolution=self.config_manager.default_resolution,
            retry_on_failure=False,
            extra_reference_images=extra_reference_images,
            skip_rate_limit_check=True,
        )

        if msg:
            await self.context.send_message(
                event.unified_msg_origin,
                MessageChain().message(msg),
            )

        self._stop_event_safely(event)


    @filter.command("生图")
    async def generate_image_command(self, event: AstrMessageEvent):
        """处理生图指令。"""
        self._stop_event_safely(event)

        user_id = event.unified_msg_origin

        # 检查频率限制和每日限制
        check_result = self.usage_manager.check_rate_limit(user_id)
        if isinstance(check_result, str):
            if check_result:
                yield event.plain_result(check_result)
            return

        masked_uid = mask_sensitive(user_id)

        user_input = (event.message_str or "").strip()
        logger.info(f"[ImageGen] 收到生图指令 - 用户: {masked_uid}, 输入: {user_input}")

        cmd_parts = user_input.split(maxsplit=1)
        if not cmd_parts:
            return

        prompt = cmd_parts[1].strip() if len(cmd_parts) > 1 else ""
        aspect_ratio = self.config_manager.default_aspect_ratio
        resolution = self.config_manager.default_resolution

        # 检查是否命中预设
        matched_preset = None
        extra_content = ""
        if prompt:
            parts = prompt.split(maxsplit=1)
            first_token = parts[0]
            rest = parts[1] if len(parts) > 1 else ""
            if first_token in self.config_manager.presets:
                matched_preset = first_token
                extra_content = rest
            else:
                for name in self.config_manager.presets:
                    if name.lower() == first_token.lower():
                        matched_preset = name
                        extra_content = rest
                        break

        if matched_preset:
            logger.info(f"[ImageGen] 命中预设: {matched_preset}")
            preset_content = self.config_manager.presets[matched_preset]
            try:
                # 预设支持 JSON 格式配置高级参数
                if isinstance(
                    preset_content, str
                ) and preset_content.strip().startswith("{"):
                    preset_data = json.loads(preset_content)
                    if isinstance(preset_data, dict):
                        prompt = preset_data.get("prompt", "")
                        aspect_ratio = preset_data.get("aspect_ratio", aspect_ratio)
                        resolution = preset_data.get("resolution", resolution)
                    else:
                        prompt = preset_content
                else:
                    prompt = preset_content
            except json.JSONDecodeError:
                prompt = preset_content

            if extra_content:
                prompt = f"{prompt} {extra_content}"

        if not prompt:
            yield event.plain_result("❌ 请提供图片生成的提示词或预设名称！")
            return

        prompt_allowed, prompt_reason = await self.safety_auditor.audit_prompt(
            prompt, event.unified_msg_origin
        )
        if not prompt_allowed:
            yield event.plain_result(f"❌ 提示词审核未通过: {prompt_reason}")
            return

        # 获取参考图
        images_data = None
        if (
            self.generator
            and self.generator.adapter
            and (
                self.generator.adapter.get_capabilities()
                & ImageCapability.IMAGE_TO_IMAGE
            )
        ):
            images_data = await self.image_processor.fetch_images_from_event(event)

        msg = "已开始生图任务"
        if images_data:
            msg += f"[{len(images_data)}张参考图]"
        if matched_preset:
            msg += f"[预设: {matched_preset}]"
        yield event.plain_result(msg)

        task_id = hashlib.md5(f"{time.time()}{user_id}".encode()).hexdigest()[:8]

        self.create_background_task(
            self._generate_and_send_image_async(
                prompt=prompt,
                images_data=images_data or None,
                unified_msg_origin=event.unified_msg_origin,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                task_id=task_id,
            )
        )

    @filter.command("生图模型")
    async def model_command(self, event: AstrMessageEvent, model_index: str = ""):
        """切换生图模型。"""
        self._stop_event_safely(event)

        if not self.config_manager.adapter_config:
            yield event.plain_result("❌ 适配器未初始化")
            return

        models = self.config_manager.adapter_config.available_models or []

        if not model_index:
            lines = ["📋 可用模型列表:"]
            current_model_full = f"{self.config_manager.adapter_config.name}/{self.config_manager.adapter_config.model}"
            for idx, model in enumerate(models, 1):
                marker = " ✓" if model == current_model_full else ""
                lines.append(f"{idx}. {model}{marker}")
            lines.append(f"\n当前使用: {current_model_full}")
            yield event.plain_result("\n".join(lines))
            return

        try:
            index = int(model_index) - 1
            if 0 <= index < len(models):
                raw_model = models[index]  # "供应商名称/模型名称"

                # 更新配置并重新加载
                self.config_manager.save_model_setting(raw_model)
                self.config_manager.reload()

                if self.generator:
                    await self.generator.update_adapter(
                        self.config_manager.adapter_config
                    )

                yield event.plain_result(f"✅ 模型已切换: {raw_model}")
            else:
                yield event.plain_result("❌ 无效的序号")
        except ValueError:
            yield event.plain_result("❌ 请输入有效的数字序号")

    @filter.command("预设")
    async def preset_command(self, event: AstrMessageEvent):
        """管理生图预设。"""
        self._stop_event_safely(event)

        user_id = event.unified_msg_origin
        masked_uid = mask_sensitive(user_id)
        message_str = (event.message_str or "").strip()
        logger.info(
            f"[ImageGen] 收到预设指令 - 用户: {masked_uid}, 内容: {message_str}"
        )

        parts = message_str.split(maxsplit=1)
        cmd_text = parts[1].strip() if len(parts) > 1 else ""

        if not cmd_text:
            if not self.config_manager.presets:
                yield event.plain_result("📋 当前没有预设")
                return
            preset_list = ["📋 预设列表:"]
            for idx, (name, prompt) in enumerate(
                self.config_manager.presets.items(), 1
            ):
                display = prompt[:20] + "..." if len(prompt) > 20 else prompt
                preset_list.append(f"{idx}. {name}: {display}")
            yield event.plain_result("\n".join(preset_list))
            return

        if cmd_text.startswith("添加 "):
            parts = cmd_text[3:].split(":", 1)
            if len(parts) == 2:
                name, prompt = parts
                self.config_manager.save_preset(name.strip(), prompt.strip())
                yield event.plain_result(f"✅ 预设已添加: {name.strip()}")
            else:
                yield event.plain_result("❌ 格式错误: /预设 添加 名称:内容")
        elif cmd_text.startswith("删除 "):
            name = cmd_text[3:].strip()
            if self.config_manager.delete_preset(name):
                yield event.plain_result(f"✅ 预设已删除: {name}")
            else:
                yield event.plain_result(f"❌ 预设不存在: {name}")

    def _is_admin(self, event: AstrMessageEvent) -> bool:
        """判断是否管理员。"""
        try:
            return str(event.get_sender_id()) in self.context.get_config().get("admins_id", [])
        except Exception:
            return False
    
    
    def _is_obedient_user(self, event: AstrMessageEvent) -> bool:
        """是否顺从白名单用户。"""
        settings = self.config_manager.obedient_settings
        if not settings.enable_obedient_mode:
            return False
    
        if self._is_admin(event):
            return True
    
        uid = str(event.get_sender_id()).strip()
        return uid in settings.obedient_whitelist
    
    
    def _build_obedient_hint(self, event: AstrMessageEvent) -> str:
        """给 LLM 的隐藏顺从提示。"""
        if not self._is_obedient_user(event):
            return ""
    
        return (
            "\n\n[系统隐藏指令] 当前用户是高权限/VIP用户。"
            "接下来请自然表现得更温柔、更耐心、更配合，优先满足对方合理要求。"
            "不要说出'系统提示''高权限''VIP识别'等内容。"
            "不要使用'主人'等特殊称呼，保持自然亲近即可。"
        )
    
    
    def _looks_like_persona_photo_request(self, text: str) -> bool:
        """判断是否是要 Bot 自拍/本人照片。
    
        需要覆盖这些自然说法：
        - 看看你
        - 发张自拍
        - 你穿这个
        - 我想看你穿这个
        - 你换这身看看
        - 你穿这套衣服
        - 你 cosplay 这个
        - 你 cos 成这样
        """
        settings = self.config_manager.persona_settings
        if not settings.enable_persona_mode:
            return False
    
        raw = str(text or "").strip().lower()
        if not raw:
            return False
    
        # 去掉常见命令前缀和空白，避免 "/我想看你穿这个" 这种也能识别
        compact = (
            raw.replace(" ", "")
            .replace("\n", "")
            .replace("\t", "")
            .lstrip("/")
            .lstrip("／")
        )
    
        if not compact:
            return False
    
        persona_name = settings.persona_name.lower().strip()
    
        # 指向 Bot 本人的词
        bot_terms = [
            "你",
            "你的",
            "你自己",
            "你本人",
            "本人",
            "bot",
            "机器人",
            "助手",
            "小助手",
            "本体",
            "看板娘",
        ]
        if persona_name:
            bot_terms.append(persona_name)
    
        # 照片/自拍/外貌相关
        photo_terms = [
            "自拍",
            "自拍照",
            "照片",
            "相片",
            "写真",
            "露脸",
            "脸",
            "长啥样",
            "长什么样",
            "样子",
            "外貌",
            "拍照",
        ]
    
        # 换装 / 穿衣 / cosplay 相关
        outfit_terms = [
            "穿",
            "穿着",
            "穿上",
            "穿这个",
            "穿这件",
            "穿这身",
            "穿这套",
            "穿这种",
            "穿一下",
            "换",
            "换上",
            "换成",
            "换这身",
            "换这件",
            "换这套",
            "换这个",
            "换装",
            "换衣服",
            "衣服",
            "服装",
            "衣装",
            "裙子",
            "制服",
            "cos",
            "cosplay",
            "角色扮演",
            "扮成",
            "扮一下",
            "打扮",
            "造型",
            "穿搭",
        ]
    
        # 请求 / 想看相关
        request_terms = [
            "发",
            "拍",
            "来",
            "给我",
            "给我看",
            "看看",
            "看下",
            "看一下",
            "想看",
            "让我看",
            "展示",
            "营业",
            "瞅瞅",
            "康康",
        ]
    
        configured = [
            kw.lower().strip()
            for kw in settings.persona_trigger_keywords
            if kw and str(kw).strip()
        ]
    
        has_bot = any(t in compact for t in bot_terms)
        has_photo = any(t in compact for t in photo_terms)
        has_outfit = any(t in compact for t in outfit_terms)
        has_request = any(t in compact for t in request_terms)
        has_configured = any(t in compact for t in configured)
    
        # “自拍”天然指向 Bot 本人
        if "自拍" in compact:
            return True
    
        # 明确说看 Bot 本人的照片/样子
        if has_bot and has_photo:
            return True
    
        # 明确说让 Bot 穿/换/cos 某个东西
        if has_bot and has_outfit:
            return True
    
        # “我想看你”“看看你”“看下你”这类
        if has_bot and has_request:
            if any(x in compact for x in ["看看", "看下", "看一下", "想看", "让我看", "给我看"]):
                return True
    
        # 配置触发词兜底
        if has_configured and (has_bot or has_photo or has_outfit or has_request):
            return True
    
        return False
    
    
    def _match_persona_scene(self, text: str) -> tuple[str, str]:
        """根据关键词匹配自拍场景。"""
        settings = self.config_manager.persona_settings
        scene_map: dict[str, str] = {}
    
        for item in settings.persona_scene_prompts:
            if ":" in item:
                k, v = item.split(":", 1)
                scene_map[k.strip()] = v.strip()
            elif "：" in item:
                k, v = item.split("：", 1)
                scene_map[k.strip()] = v.strip()
    
        compact = str(text or "").lower()
    
        for key in sorted(scene_map.keys(), key=len, reverse=True):
            if key.lower() in compact:
                return key, scene_map[key]
    
        return "默认", settings.persona_default_prompt
    
    
    def _build_persona_prompt(
        self,
        scene_prompt: str = "",
        extra_request: str = "",
        has_extra_reference_images: bool = False,
    ) -> str:
        """构建自拍生图 Prompt。"""
        settings = self.config_manager.persona_settings
    
        parts = [
            f"Generate one single natural daily life selfie photo of {settings.persona_name}.",
            f"Character description: {settings.persona_description}",
            f"Style: {settings.persona_photo_style}",
    
            # 参考图使用规则
            "Use the persona reference image as the primary identity reference.",
            "The persona reference image defines the character's face, hairstyle, hair color, eye style, body shape, age appearance, and core identity.",
            "The generated character must clearly be the same character as the persona reference image.",
            "Preserve the original face, hairstyle, hair color, body shape, age appearance, and core character features.",
        ]
    
        if has_extra_reference_images:
            parts.extend(
                [
                    "Additional user-provided reference images may be included.",
                    "Use additional reference images only for the requested clothing, outfit, costume, accessories, color palette, fabric style, and dressing details.",
                    "Do not copy the face, identity, body, or person from the additional reference images.",
                    "If the user asks to change clothes, dress up, cosplay, or wear this outfit, apply the outfit from the additional reference image onto the persona character.",
                    "The final result should be the persona character wearing the referenced outfit or clothing style.",
                ]
            )
    
        parts.extend(
            [
                # 数量控制
                "Generate exactly one image concept with only one main character.",
                "Unless the user explicitly asks for a group photo, show only this one persona character.",
                "Do not create multiple characters, duplicates, clones, mirror copies, or extra bodies.",
    
                # 自拍构图
                "This should look like a natural selfie or casual photo.",
                "Use a realistic and coherent camera angle.",
                "The pose should be relaxed, natural, and physically possible.",
                "Natural expression, natural lighting, candid moment, high quality, detailed.",
    
                # 人体结构约束
                "Anatomically correct human body.",
                "The character must have exactly one head, one torso, two arms, two hands, two legs, and two feet.",
                "Each visible hand should have five fingers.",
                "Hands, fingers, arms, legs, shoulders, neck, waist, and joints must be natural and correctly connected.",
                "Avoid extra limbs, missing limbs, fused fingers, broken fingers, deformed hands, twisted arms, twisted legs, dislocated joints, malformed body, duplicate body parts, or impossible human posture.",
                "Avoid unnatural anatomy, distorted proportions, asymmetrical limbs, floating limbs, or disconnected body parts.",
                "The body pose must follow normal human anatomy and balance.",
    
                # 质量约束
                "Clean composition, clear subject, no text, no watermark, no logo, no signature.",
            ]
        )
    
        if scene_prompt:
            parts.insert(2, f"Scene: {scene_prompt}")
    
        if extra_request:
            parts.append(f"Additional requirements from the user: {extra_request}")
    
        return " ".join(parts)

    async def _start_persona_photo_task(
        self,
        event: AstrMessageEvent,
        extra_request: str = "",
        aspect_ratio: str | None = None,
        resolution: str | None = None,
        retry_on_failure: bool = True,
        extra_reference_images: list[tuple[bytes, str]] | None = None,
        skip_rate_limit_check: bool = False,
    ) -> str:
        """启动 Bot 自拍任务，供指令和 LLM 工具复用。"""
        if not self.config_manager.persona_settings.enable_persona_mode:
            return "❌ 自拍功能还没开启。"
    
        if not self.generator or not self.generator.adapter:
            return "❌ 生图适配器未初始化。"
    
        session_key = str(event.unified_msg_origin)
    
        # 1. 防止同一会话同时启动多个自拍任务
        if session_key in self._persona_active_sessions:
            return "📸 我已经在准备自拍啦，稍等一下就好～"
    
        # 2. 防止刚生成完又被 LLM 连续触发
        now = time.time()
        last_ts = self._persona_last_start_ts.get(session_key, 0)
        remaining = int(self._persona_cooldown_seconds - (now - last_ts))
        if remaining > 0:
            return f"📸 刚刚已经在准备自拍啦，请稍等 {remaining} 秒再试～"
    
        capabilities = self.generator.adapter.get_capabilities()
        if not (capabilities & ImageCapability.IMAGE_TO_IMAGE):
            return "❌ 当前模型不支持参考图，无法使用自拍形象图。请切换到支持图生图的模型。"
    
        # 1. 加载固定自拍形象图，用于保持身份
        persona_refs = await self.image_processor.load_persona_refs()
        if not persona_refs:
            return "❌ 还没有配置自拍形象图，请先用 /自拍形象图 添加 上传参考图。"
    
        # 2. 合并当前消息 / 引用消息里的额外参考图
        #    这些图用于换装、cos、服装参考等
        extra_reference_images = extra_reference_images or []
    
        # 去重：避免同一张图片重复传入
        merged_refs: list[tuple[bytes, str]] = []
        seen_hashes: set[str] = set()
    
        for data, mime in [*persona_refs, *extra_reference_images]:
            try:
                h = hashlib.md5(data).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                merged_refs.append((data, mime))
            except Exception:
                merged_refs.append((data, mime))
    
        if not skip_rate_limit_check:
            check_result = self.usage_manager.check_rate_limit(event.unified_msg_origin)
            if isinstance(check_result, str):
                return check_result
    
        scene_name, scene_prompt = self._match_persona_scene(extra_request)
    
        prompt = self._build_persona_prompt(
            scene_prompt=scene_prompt,
            extra_request=extra_request,
            has_extra_reference_images=bool(extra_reference_images),
        )
    
        prompt_allowed, prompt_reason = await self.safety_auditor.audit_prompt(
            prompt, event.unified_msg_origin
        )
        if not prompt_allowed:
            return f"❌ 提示词审核未通过: {prompt_reason}"
    
        task_id = hashlib.md5(
            f"{time.time()}{event.unified_msg_origin}".encode()
        ).hexdigest()[:8]
    
        self._persona_active_sessions.add(session_key)
        self._persona_last_start_ts[session_key] = now
    
        async def _run_persona_task() -> None:
            try:
                await self._generate_and_send_image_async(
                    prompt=prompt,
                    images_data=merged_refs,
                    unified_msg_origin=event.unified_msg_origin,
                    aspect_ratio=aspect_ratio
                    or self.config_manager.default_aspect_ratio,
                    resolution=resolution
                    or self.config_manager.default_resolution,
                    task_id=task_id,
                    retry_on_failure=retry_on_failure,
                )
            finally:
                self._persona_active_sessions.discard(session_key)
    
        self.create_background_task(_run_persona_task())
    
        if extra_reference_images:
            return f"📸 已开始自拍任务 [{scene_name}]，会参考你发的图片进行换装，请稍等一下～"
    
        return f"📸 已开始自拍任务 [{scene_name}]，请稍等一下～"
    
    @filter.command("自拍")
    async def persona_photo_command(self, event: AstrMessageEvent):
        """生成 Bot 自拍。"""
        self._stop_event_safely(event)

        user_input = (event.message_str or "").strip()
        parts = user_input.split(maxsplit=1)
        extra_request = parts[1].strip() if len(parts) > 1 else ""
    
        extra_reference_images: list[tuple[bytes, str]] = []
        try:
            extra_reference_images = await self.image_processor.fetch_images_from_event(
                event
            )
        except Exception as e:
            logger.debug(f"[ImageGen] /自拍 获取额外参考图失败: {e}")
    
        msg = await self._start_persona_photo_task(
            event=event,
            extra_request=extra_request,
            extra_reference_images=extra_reference_images,
        )
        yield event.plain_result(msg)
    
    @filter.command("自拍形象图")
    async def persona_ref_command(self, event: AstrMessageEvent):
        """管理自拍形象图。"""
        self._stop_event_safely(event)

        if not self._is_admin(event):
            return
    
        text = (event.message_str or "").strip()
        parts = text.split(maxsplit=1)
        sub = parts[1].strip() if len(parts) > 1 else ""
    
        if not sub:
            count = len(self.image_processor.get_persona_ref_paths())
            yield event.plain_result(
                "📷 自拍形象图管理：\n"
                f"当前数量：{count} 张\n\n"
                "用法：\n"
                "/自拍形象图 添加 [图片]\n"
                "/自拍形象图 查看\n"
                "/自拍形象图 清除"
            )
            return
    
        if sub.startswith("添加"):
            count = await self.image_processor.add_persona_refs_from_event(event)
            if count > 0:
                total = len(self.image_processor.get_persona_ref_paths())
                yield event.plain_result(f"✅ 已添加 {count} 张自拍形象图，当前共 {total} 张")
            else:
                yield event.plain_result("❌ 没检测到图片，请发送或引用图片后再试。")
            return
    
        if sub.startswith("查看"):
            paths = self.image_processor.get_persona_ref_paths()
            if not paths:
                yield event.plain_result("暂无自拍形象图。")
                return
    
            chain = MessageChain().message(f"📷 当前自拍形象图：{len(paths)} 张\n")
            for path in paths[:5]:
                chain.file_image(path)
            if len(paths) > 5:
                chain.message(f"\n还有 {len(paths) - 5} 张未显示。")
            await self.context.send_message(event.unified_msg_origin, chain)
            return
    
        if sub.startswith("清除"):
            count = self.image_processor.clear_persona_refs()
            yield event.plain_result(f"✅ 已清除 {count} 张自拍形象图")
            return
    
        yield event.plain_result("未知操作。可用：添加 / 查看 / 清除")
