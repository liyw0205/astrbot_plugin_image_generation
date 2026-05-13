"""
LLM 可调用的图像生成工具模块
"""

from __future__ import annotations

import hashlib
import random
import time
from typing import TYPE_CHECKING, Any

from pydantic import Field
from pydantic.dataclasses import dataclass as pydantic_dataclass

from astrbot.api import logger
from astrbot.api.event import MessageChain
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.tool import FunctionTool, ToolExecResult
from astrbot.core.astr_agent_context import AstrAgentContext

from .types import ImageCapability

if TYPE_CHECKING:
    pass


@pydantic_dataclass
class ImageGenerationTool(FunctionTool[AstrAgentContext]):
    """LLM 可调用的图像生成工具。"""

    name: str = "generate_image"
    description: str = (
        "使用生图模型生成或修改图片。"
        "如果用户要求看你的自拍、照片、样子、露脸、换装、穿搭、cos、写真，"
        "也可以调用本工具，插件会自动使用 Bot 自拍形象图生成你的照片。"
        "注意：当用户是在要求看'你'、'你的样子'、'你的照片'、'你的自拍'、"
        "'你穿某种衣服的样子'、'你换装'、'你cos'时，"
        "不要把它改写成普通角色生图，要保留指向 Bot 本人的含义。"
    )
    parameters: dict = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": (
                        "生图时使用的提示词，要将用户的意图原样传达给模型。"
                        "如果用户提到了画图但没有具体描述，请根据上下文推断或提示用户描述。"
                        "如果用户是在要你的自拍、照片、露脸、换装、写真、穿搭、cos，"
                        "也请把用户原话或整理后的要求放在这里，插件会自动走自拍形象图。"
                        "重要：如果用户说'看看你'、'看一下你'、'你的样子'、"
                        "'你穿xxx的样子'、'你换装'、'你cos'、'发你的照片'，"
                        "请保留'你'或'你的'这类指向 Bot 本人的表达，"
                        "不要改写成普通的'一个女孩'、'一个角色'。"
                    ),
                },
                "aspect_ratio": {
                    "type": "string",
                    "description": "图片宽高比。如果不确定，请使用'自动'。",
                    "enum": [
                        "自动",
                        "1:1",
                        "2:3",
                        "3:2",
                        "3:4",
                        "4:3",
                        "4:5",
                        "5:4",
                        "9:16",
                        "16:9",
                        "21:9",
                    ],
                    "default": "自动",
                },
                "resolution": {
                    "type": "string",
                    "description": "图片质量/分辨率。默认使用 '1K'。",
                    "enum": ["1K", "2K", "4K"],
                    "default": "1K",
                },
                "avatar_references": {
                    "type": "array",
                    "description": (
                        "当需要使用某人的头像时使用。"
                        "'self'表示机器人，'sender'表示发送者，也可以直接使用ID做参数。"
                    ),
                    "items": {"type": "string"},
                },
            },
            "required": ["prompt"],
        }
    )

    # 使用 Any 避免 Pydantic 循环引用问题
    # 实际类型为 ImageGenerationPlugin
    plugin: Any = None

    async def _send_random_progress_message(
        self,
        plugin: Any,
        event: Any,
        *,
        persona: bool = False,
        has_images: bool = False,
    ) -> None:
        """LLM Tool 内部调用时，主动发送一条随机等待提示。

        作用：
        某些 LLM / 平台在工具调用期间不会向用户展示任何内容，
        用户会感觉机器人卡住。这里由插件主动发一条简短提示。

        persona=True:
            用于 Bot 自拍 / 本人照片场景，可以使用“照片”表述。
        has_images=True:
            用于普通图生图 / 参考图场景，使用“参考图 / 图片”表述。
        persona=False 且 has_images=False:
            普通文生图，使用“图片 / 图”表述，不说“照片”。
        """
        try:
            if not plugin or not event:
                return

            if persona:
                # 自拍 / 本人照片场景，可以说“照片”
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
                # 普通图生图 / 参考图场景，不说自拍照片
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
                # 普通文生图，不使用“照片”两个字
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

            text = random.choice(messages)

            await plugin.context.send_message(
                event.unified_msg_origin,
                MessageChain().message(text),
            )
        except Exception as e:
            logger.debug(f"[ImageGen] 发送 LLM Tool 等待提示失败: {e}")

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs: Any
    ) -> ToolExecResult:
        """执行工具调用。"""

        # 1. 获取提示词
        prompt = kwargs.get("prompt", "")
        if isinstance(prompt, str):
            prompt = prompt.strip()
        else:
            prompt = str(prompt or "").strip()

        if not prompt:
            return "❌ 请提供图片生成的提示词"

        plugin = self.plugin
        if not plugin:
            return "❌ 插件未正确初始化 (Plugin instance missing)"

        # 2. 获取事件上下文
        event = None
        if hasattr(context, "context") and isinstance(
            context.context, AstrAgentContext
        ):
            event = context.context.event
        elif isinstance(context, dict):
            event = context.get("event")

        if not event:
            logger.warning(
                f"[ImageGen] 工具调用上下文缺少事件。上下文类型: {type(context)}"
            )
            return "❌ 无法获取当前消息上下文"

        raw_user_text = ""
        try:
            raw_user_text = getattr(event, "message_str", "") or ""
            raw_user_text = str(raw_user_text).strip()
        except Exception as e:
            logger.debug(f"[ImageGen] 获取用户原始消息失败: {e}")
            raw_user_text = ""

        progress_sent = False

        # 3. 检查频率限制和每日限制
        check_result = plugin.usage_manager.check_rate_limit(event.unified_msg_origin)
        if isinstance(check_result, str):
            if check_result:
                logger.warning(
                    f"[ImageGen] 工具调用触发限制: {check_result} "
                    f"(用户: {event.unified_msg_origin})"
                )
            return check_result

        # 4. 检查 API Key
        if (
            not plugin.config_manager.adapter_config
            or not plugin.config_manager.adapter_config.api_keys
        ):
            logger.warning(
                f"[ImageGen] 工具调用失败: 未配置 API Key "
                f"(用户: {event.unified_msg_origin})"
            )
            return "❌ 未配置 API Key，无法生成图片"

        # 5. 尽早判断是否为自拍 / 本人照片请求，并提前发送等待提示
        #
        # 这里要放在 AI 审核、图片下载、启动任务之前。
        # 否则某些 LLM 内部工具调用时，用户会等很久都看不到任何反馈。
        early_looks_like_persona = False
        try:
            if hasattr(plugin, "_looks_like_persona_photo_request"):
                early_looks_like_persona = bool(
                    plugin._looks_like_persona_photo_request(prompt)
                    or plugin._looks_like_persona_photo_request(raw_user_text)
                )
        except Exception as e:
            logger.debug(f"[ImageGen] LLM Tool 早期自拍判断失败: {e}")

        try:
            if hasattr(plugin, "send_random_progress_message"):
                await plugin.send_random_progress_message(
                    event,
                    persona=early_looks_like_persona,
                    has_images=False,
                )
            else:
                await self._send_random_progress_message(
                    plugin,
                    event,
                    persona=early_looks_like_persona,
                    has_images=False,
                )
            progress_sent = True
        except Exception as e:
            logger.debug(f"[ImageGen] LLM Tool 早期等待提示发送失败: {e}")

        # 6. 提示词审核
        prompt_allowed, prompt_reason = await plugin.safety_auditor.audit_prompt(
            prompt, event.unified_msg_origin
        )
        if not prompt_allowed:
            return f"❌ 提示词审核未通过: {prompt_reason}"

        # 7. LLM 自拍分流
        #
        # 同时检测：
        # - LLM 传给工具的 prompt
        # - 用户原始消息 event.message_str
        #
        # 这样可以避免 LLM 把“看一下你穿汉服的样子”
        # 改写成“一个女孩穿汉服”后误走普通文生图。
        try:
            looks_like_persona = False

            if hasattr(plugin, "_looks_like_persona_photo_request"):
                looks_like_persona = bool(
                    plugin._looks_like_persona_photo_request(prompt)
                    or plugin._looks_like_persona_photo_request(raw_user_text)
                )

            if looks_like_persona:
                if not hasattr(plugin, "_start_persona_photo_task"):
                    return "❌ 自拍功能未正确接入，请检查插件代码。"

                extra_request = raw_user_text or prompt

                # 尝试提取当前消息 / 引用消息中的图片，
                # 作为额外换装 / cos / 服装参考图。
                extra_reference_images: list[tuple[bytes, str]] = []
                try:
                    if (
                        plugin.generator
                        and plugin.generator.adapter
                        and (
                            plugin.generator.adapter.get_capabilities()
                            & ImageCapability.IMAGE_TO_IMAGE
                        )
                    ):
                        extra_reference_images = (
                            await plugin.image_processor.fetch_images_from_event(event)
                        )
                        if extra_reference_images:
                            logger.info(
                                f"[ImageGen] LLM 自拍分流已提取 "
                                f"{len(extra_reference_images)} 张额外参考图"
                            )
                except Exception as e:
                    logger.error(
                        f"[ImageGen] LLM 自拍分流提取额外参考图失败: {e}",
                        exc_info=True,
                    )
                    extra_reference_images = []

                msg = await plugin._start_persona_photo_task(
                    event=event,
                    extra_request=extra_request,
                    aspect_ratio=kwargs.get("aspect_ratio")
                    or plugin.config_manager.default_aspect_ratio,
                    resolution=kwargs.get("resolution")
                    or plugin.config_manager.default_resolution,
                    retry_on_failure=False,
                    extra_reference_images=extra_reference_images,
                    skip_rate_limit_check=True,
                )

                if (
                    not progress_sent
                    and isinstance(msg, str)
                    and msg.startswith("📸 已开始自拍任务")
                ):
                    if hasattr(plugin, "send_random_progress_message"):
                        await plugin.send_random_progress_message(
                            event,
                            persona=True,
                        )
                    else:
                        await self._send_random_progress_message(
                            plugin,
                            event,
                            persona=True,
                        )
                    progress_sent = True

                obedient_hint = ""
                if hasattr(plugin, "_build_obedient_hint"):
                    obedient_hint = plugin._build_obedient_hint(event)

                if obedient_hint:
                    return (
                        "TOOL_RESULT: persona_photo_task_started.\n"
                        f"task_message={msg}\n"
                        f"{obedient_hint}\n"
                        "The plugin has already notified the user and started the background task.\n"
                        "Do not call any image generation tool again.\n"
                        "Do not describe the image.\n"
                        "Do not send another user-facing message.\n"
                        "End this turn."
                    )

                return (
                    "TOOL_RESULT: persona_photo_task_started.\n"
                    f"task_message={msg}\n"
                    "The plugin has already notified the user and started the background task.\n"
                    "Do not call any image generation tool again.\n"
                    "Do not describe the image.\n"
                    "Do not send another user-facing message.\n"
                    "End this turn."
                )
        except Exception as e:
            logger.error(f"[ImageGen] LLM 自拍分流失败: {e}", exc_info=True)
            # 自拍分流异常时不直接中断，继续尝试普通生图流程

        # 8. 获取上下文参考图
        images_data: list[tuple[bytes, str]] = []
        capabilities = (
            plugin.generator.adapter.get_capabilities()
            if plugin.generator and plugin.generator.adapter
            else ImageCapability.NONE
        )

        try:
            if capabilities & ImageCapability.IMAGE_TO_IMAGE:
                images_data = await plugin.image_processor.fetch_images_from_event(
                    event
                )

                # 处理头像引用参数
                avatar_refs = kwargs.get("avatar_references", [])
                if avatar_refs and isinstance(avatar_refs, list):
                    for ref in avatar_refs:
                        if not isinstance(ref, str):
                            continue

                        ref = ref.strip().lower()
                        user_id = None

                        if ref == "self":
                            user_id = str(event.get_self_id())
                        elif ref == "sender":
                            user_id = str(
                                event.get_sender_id() or event.unified_msg_origin
                            )
                        else:
                            # 简单的 QQ / ID 校验
                            if ref.isdigit():
                                user_id = ref

                        if user_id:
                            avatar_data = await plugin.image_processor.get_avatar(
                                user_id
                            )
                            if avatar_data:
                                images_data.append((avatar_data, "image/jpeg"))
                                logger.info(
                                    f"[ImageGen] 已添加 {user_id} 的头像作为参考图"
                                )
        except Exception as e:
            logger.error(f"[ImageGen] 处理参考图失败: {e}", exc_info=True)
            # 参考图处理失败不影响文生图流程，记录日志继续执行

        # 如果早期提示没发成功，此时补发一次。
        # 注意：
        # - 普通图生图用 has_images=True，提示里会说“参考图”
        # - 普通文生图用 has_images=False，提示里会说“图片 / 图”
        if not progress_sent:
            if hasattr(plugin, "send_random_progress_message"):
                await plugin.send_random_progress_message(
                    event,
                    persona=False,
                    has_images=bool(images_data),
                )
            else:
                await self._send_random_progress_message(
                    plugin,
                    event,
                    persona=False,
                    has_images=bool(images_data),
                )
            progress_sent = True

        # 9. 生成任务 ID
        task_id = hashlib.md5(
            f"{time.time()}{event.unified_msg_origin}".encode()
        ).hexdigest()[:8]

        # 10. 创建后台任务进行生图
        # LLM Tool 调用时禁用失败重试，失败即结束。
        plugin.create_background_task(
            plugin._generate_and_send_image_async(
                prompt=prompt,
                images_data=images_data or None,
                unified_msg_origin=event.unified_msg_origin,
                aspect_ratio=kwargs.get("aspect_ratio")
                or plugin.config_manager.default_aspect_ratio,
                resolution=kwargs.get("resolution")
                or plugin.config_manager.default_resolution,
                task_id=task_id,
                retry_on_failure=False,
            )
        )

        mode = "图生图" if images_data else "文生图"

        # 11. 顺从模式提示注入
        obedient_hint = ""
        try:
            if hasattr(plugin, "_build_obedient_hint"):
                obedient_hint = plugin._build_obedient_hint(event)
        except Exception as e:
            logger.debug(f"[ImageGen] 构建顺从提示失败: {e}")

        if obedient_hint:
            return (
                "TOOL_RESULT: image_generation_task_started.\n"
                f"task_id={task_id}\n"
                f"mode={mode}\n"
                f"{obedient_hint}\n"
                "The plugin has already notified the user and started the background task.\n"
                "Do not call any image generation tool again.\n"
                "Do not describe the image.\n"
                "Do not send another user-facing message.\n"
                "End this turn."
            )

        return (
            "TOOL_RESULT: image_generation_task_started.\n"
            f"task_id={task_id}\n"
            f"mode={mode}\n"
            "The plugin has already notified the user and started the background task.\n"
            "Do not call any image generation tool again.\n"
            "Do not describe the image.\n"
            "Do not send another user-facing message.\n"
            "End this turn."
        )


def adjust_tool_parameters(
    tool: ImageGenerationTool, capabilities: ImageCapability
) -> None:
    """根据适配器能力动态调整工具参数。"""
    props = tool.parameters["properties"]

    if not (capabilities & ImageCapability.ASPECT_RATIO):
        if "aspect_ratio" in props:
            del props["aspect_ratio"]
            logger.debug("[ImageGen] 适配器不支持宽高比，已从工具参数中移除")

    if not (capabilities & ImageCapability.RESOLUTION):
        if "resolution" in props:
            del props["resolution"]
            logger.debug("[ImageGen] 适配器不支持分辨率，已从工具参数中移除")

    if not (capabilities & ImageCapability.IMAGE_TO_IMAGE):
        if "avatar_references" in props:
            del props["avatar_references"]
            logger.debug("[ImageGen] 适配器不支持参考图，已从工具参数中移除头像引用")