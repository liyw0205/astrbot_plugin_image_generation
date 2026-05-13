"""
插件配置管理模块
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from astrbot.api import logger
from astrbot.core.config.astrbot_config import AstrBotConfig

from .types import AdapterConfig, AdapterType


@dataclass
class UsageSettings:
    """用户使用限制设置。"""

    rate_limit_seconds: int = 0
    enable_daily_limit: bool = False
    daily_limit_count: int = 10
    max_image_size_mb: int = 10
    umo_blacklist: list[str] = field(default_factory=list)
    blacklist_block_message: str = "❌ 当前会话已被加入黑名单，无法使用生图功能"


@dataclass
class ObedientSettings:
    """顺从模式设置。"""

    enable_obedient_mode: bool = False
    obedient_whitelist: list[str] = field(default_factory=list)


@dataclass
class PersonaSettings:
    """Bot 自拍/人设设置。"""

    enable_persona_mode: bool = False
    persona_name: str = "小助手"
    persona_description: str = "一个可爱的二次元女孩"
    persona_photo_style: str = "日常生活风格，自然光线，真实感"
    persona_default_prompt: str = "一张自然的日常生活照片，姿态和表情自然"
    persona_trigger_keywords: list[str] = field(
        default_factory=lambda: ["自拍", "拍照", "看看你", "发照片", "你长啥样"]
    )
    persona_scene_prompts: list[str] = field(default_factory=list)


@dataclass
class CacheSettings:
    """缓存设置。"""

    max_cache_count: int = 100
    cleanup_interval_hours: int = 24


@dataclass
class GenerationSettings:
    """生成设置。"""

    default_aspect_ratio: str = "自动"
    default_resolution: str = "1K"
    max_concurrent_tasks: int = 3
    show_generation_info: bool = False
    show_model_info: bool = False


@dataclass
class PromptAuditSettings:
    """生图前提示词审核设置。"""

    blocked_words: list[str] = field(default_factory=list)
    enable_ai_audit: bool = False
    ai_provider_id: str = ""
    ai_prompt: str = (
        "你是生图安全审核员。请判断以下用户提示词是否安全且可用于常规图像生成。\n"
        "用户提示词：{prompt}\n"
        '仅输出 JSON：{"allow": true/false, "reason": "简短原因"}。'
    )


@dataclass
class ImageAuditSettings:
    """生图后图片审核设置。"""

    enable_ai_audit: bool = False
    ai_provider_id: str = ""
    ai_prompt: str = (
        "你是图像内容安全审核员。请判断输入图片是否安全且可发送给普通用户。"
        '仅输出 JSON：{"allow": true/false, "reason": "简短原因"}。'
    )


@dataclass
class SafetyAuditSettings:
    """安全审核总设置。"""

    umo_whitelist: list[str] = field(default_factory=list)
    prompt_audit: PromptAuditSettings = field(default_factory=PromptAuditSettings)
    image_audit: ImageAuditSettings = field(default_factory=ImageAuditSettings)


@dataclass
class PluginConfig:
    """完整的插件配置。"""

    adapter_config: AdapterConfig | None = None
    usage_settings: UsageSettings = field(default_factory=UsageSettings)
    cache_settings: CacheSettings = field(default_factory=CacheSettings)
    generation_settings: GenerationSettings = field(default_factory=GenerationSettings)
    safety_audit_settings: SafetyAuditSettings = field(
        default_factory=SafetyAuditSettings
    )
    obedient_settings: ObedientSettings = field(default_factory=ObedientSettings)
    persona_settings: PersonaSettings = field(default_factory=PersonaSettings)
    presets: dict[str, Any] = field(default_factory=dict)
    enable_llm_tool: bool = True


class ConfigManager:
    """插件配置管理器。"""

    def __init__(self, config: AstrBotConfig):
        self._config = config
        self._plugin_config: PluginConfig = PluginConfig()
        self._all_provider_configs: list[AdapterConfig] = []  # 保存所有供应商配置
        self.load()

    def load(self) -> PluginConfig:
        """加载并解析插件配置。"""
        gen_cfg = self._config.get("generation", {})
        user_limits_cfg = self._config.get("user_limits", {})
        cache_cfg = self._config.get("cache", {})
        safety_cfg = self._config.get("safety_audit", {})
        api_providers_raw = self._config.get("api_providers", [])
        obedient_cfg = self._config.get("obedient_mode", {})
        persona_cfg = self._config.get("persona", {})

        self._plugin_config.enable_llm_tool = self._config.get("enable_llm_tool", True)

        # 1. 收集所有供应商配置
        all_provider_configs: list[AdapterConfig] = []
        for provider_item in api_providers_raw:
            if not isinstance(provider_item, dict):
                continue

            adapter_type_str = provider_item.get("__template_key")
            if not adapter_type_str:
                continue

            try:
                adapter_type = AdapterType(adapter_type_str)
            except ValueError:
                logger.warning(f"[ImageGen] 忽略未知适配器类型: {adapter_type_str}")
                continue

            name = provider_item.get("name", "")
            base_url = (provider_item.get("base_url") or "").strip()
            api_keys = [k for k in provider_item.get("api_keys", []) if k]
            available_models = provider_item.get("available_models") or []
            proxy = (provider_item.get("proxy") or "").strip() or None
            capability_options = self._parse_capability_options(provider_item)

            # 解析适配器特有配置
            extra: dict[str, Any] = {}
            if adapter_type == AdapterType.OPENAI:
                extra["model_family"] = provider_item.get("model_family", "auto")

            all_provider_configs.append(
                AdapterConfig(
                    type=adapter_type,
                    name=name,
                    base_url=self._clean_base_url(base_url),
                    api_keys=api_keys,
                    available_models=available_models,
                    proxy=proxy,
                    timeout=gen_cfg.get("timeout", 180),
                    max_retry_attempts=gen_cfg.get("max_retry_attempts", 3),
                    capability_options=capability_options,
                    extra=extra,
                )
            )

        # 保存所有供应商配置供后续使用
        self._all_provider_configs = all_provider_configs

        # 2. 获取当前选择的模型
        model_setting = gen_cfg.get("model", "")

        # 3. 匹配当前适配器
        matched_config = None
        current_model = ""

        if "/" in model_setting:
            try:
                target_provider_name, target_model = model_setting.split("/", 1)
                for cfg in all_provider_configs:
                    if cfg.name == target_provider_name:
                        matched_config = cfg
                        current_model = target_model
                        break
            except ValueError:
                logger.warning(
                    f"[ImageGen] 模型设置格式错误: {model_setting}，期望格式为 '供应商/模型'"
                )

        # 如果没匹配到（或者没设置），取第一个可用的
        if not matched_config and all_provider_configs:
            matched_config = all_provider_configs[0]
            current_model = (
                matched_config.available_models[0]
                if matched_config.available_models
                else ""
            )
            logger.info(
                f"[ImageGen] 未匹配到当前模型配置，默认使用: {matched_config.name}/{current_model}"
            )

        if matched_config:
            self._plugin_config.adapter_config = matched_config
            self._plugin_config.adapter_config.model = current_model
            # 将所有可用模型汇总，供切换指令使用，格式为 "供应商名称/模型名称"
            all_available_models = []
            for cfg in all_provider_configs:
                for m in cfg.available_models:
                    all_available_models.append(f"{cfg.name}/{m}")
            self._plugin_config.adapter_config.available_models = all_available_models
        else:
            self._plugin_config.adapter_config = None
            logger.error("[ImageGen] 未找到任何有效的生图模型配置")

        # 用户限制设置
        umo_blacklist_raw = user_limits_cfg.get("umo_blacklist", [])
        umo_blacklist: list[str] = []
        if isinstance(umo_blacklist_raw, list):
            umo_blacklist = [
                str(umo).strip() for umo in umo_blacklist_raw if str(umo).strip()
            ]
        blacklist_block_message = str(
            user_limits_cfg.get(
                "blacklist_block_message", UsageSettings.blacklist_block_message
            )
        ).strip()

        self._plugin_config.usage_settings = UsageSettings(
            rate_limit_seconds=max(0, user_limits_cfg.get("rate_limit_seconds", 0)),
            max_image_size_mb=max(1, user_limits_cfg.get("max_image_size_mb", 10)),
            enable_daily_limit=user_limits_cfg.get("enable_daily_limit", False),
            daily_limit_count=max(1, user_limits_cfg.get("daily_limit_count", 10)),
            umo_blacklist=umo_blacklist,
            blacklist_block_message=blacklist_block_message,
        )

        # 缓存设置
        self._plugin_config.cache_settings = CacheSettings(
            max_cache_count=max(1, cache_cfg.get("max_cache_count", 100)),
            cleanup_interval_hours=max(1, cache_cfg.get("cleanup_interval_hours", 24)),
        )

        # 生成设置
        self._plugin_config.generation_settings = GenerationSettings(
            default_aspect_ratio=gen_cfg.get("default_aspect_ratio", "自动"),
            default_resolution=gen_cfg.get("default_resolution", "1K"),
            max_concurrent_tasks=max(1, gen_cfg.get("max_concurrent_tasks", 3)),
            show_generation_info=gen_cfg.get("show_generation_info", False),
            show_model_info=gen_cfg.get("show_model_info", False),
        )

        # 顺从模式
        obedient_whitelist_raw = obedient_cfg.get("obedient_whitelist", [])
        obedient_whitelist: list[str] = []
        if isinstance(obedient_whitelist_raw, list):
            obedient_whitelist = [
                str(uid).strip() for uid in obedient_whitelist_raw if str(uid).strip()
            ]
        
        self._plugin_config.obedient_settings = ObedientSettings(
            enable_obedient_mode=bool(obedient_cfg.get("enable_obedient_mode", False)),
            obedient_whitelist=obedient_whitelist,
        )
        
        # 自拍 / 人设模式
        trigger_keywords_raw = persona_cfg.get(
            "persona_trigger_keywords",
            ["自拍", "拍照", "看看你", "发照片", "你长啥样"],
        )
        if isinstance(trigger_keywords_raw, str):
            trigger_keywords = [
                x.strip() for x in trigger_keywords_raw.split(",") if x.strip()
            ]
        elif isinstance(trigger_keywords_raw, list):
            trigger_keywords = [
                str(x).strip() for x in trigger_keywords_raw if str(x).strip()
            ]
        else:
            trigger_keywords = []
        
        scene_prompts_raw = persona_cfg.get("persona_scene_prompts", [])
        if not isinstance(scene_prompts_raw, list):
            scene_prompts_raw = []
        
        self._plugin_config.persona_settings = PersonaSettings(
            enable_persona_mode=bool(persona_cfg.get("enable_persona_mode", False)),
            persona_name=str(persona_cfg.get("persona_name", "小助手")).strip() or "小助手",
            persona_description=str(
                persona_cfg.get("persona_description", "一个可爱的二次元女孩")
            ).strip(),
            persona_photo_style=str(
                persona_cfg.get("persona_photo_style", "日常生活风格，自然光线，真实感")
            ).strip(),
            persona_default_prompt=str(
                persona_cfg.get("persona_default_prompt", "一张自然的日常生活照片，姿态和表情自然")
            ).strip(),
            persona_trigger_keywords=trigger_keywords,
            persona_scene_prompts=[str(x).strip() for x in scene_prompts_raw if str(x).strip()],
        )

        # 安全审核设置
        prompt_audit_cfg = safety_cfg.get("prompt_audit", {})
        image_audit_cfg = safety_cfg.get("image_audit", {})
        umo_whitelist_raw = safety_cfg.get("umo_whitelist", [])

        blocked_words_raw = prompt_audit_cfg.get("blocked_words", [])
        blocked_words: list[str] = []
        if isinstance(blocked_words_raw, list):
            blocked_words = [
                str(word).strip() for word in blocked_words_raw if str(word).strip()
            ]

        umo_whitelist: list[str] = []
        if isinstance(umo_whitelist_raw, list):
            umo_whitelist = [
                str(umo).strip() for umo in umo_whitelist_raw if str(umo).strip()
            ]

        self._plugin_config.safety_audit_settings = SafetyAuditSettings(
            umo_whitelist=umo_whitelist,
            prompt_audit=PromptAuditSettings(
                blocked_words=blocked_words,
                enable_ai_audit=bool(prompt_audit_cfg.get("enable_ai_audit", False)),
                ai_provider_id=str(prompt_audit_cfg.get("ai_provider_id", "")).strip(),
                ai_prompt=str(
                    prompt_audit_cfg.get(
                        "ai_prompt",
                        PromptAuditSettings.ai_prompt,
                    )
                ).strip(),
            ),
            image_audit=ImageAuditSettings(
                enable_ai_audit=bool(image_audit_cfg.get("enable_ai_audit", False)),
                ai_provider_id=str(image_audit_cfg.get("ai_provider_id", "")).strip(),
                ai_prompt=str(
                    image_audit_cfg.get(
                        "ai_prompt",
                        ImageAuditSettings.ai_prompt,
                    )
                ).strip(),
            ),
        )

        # 预设
        self._plugin_config.presets = self._load_presets(
            self._config.get("presets", [])
        )

        return self._plugin_config

    def reload(self) -> PluginConfig:
        """重新加载配置。"""
        return self.load()

    def _parse_capability_options(
        self, provider_item: dict[str, Any]
    ) -> dict[str, bool]:
        """解析供应商能力配置（完全由配置驱动）。"""
        raw = provider_item.get("capability_options", [])

        supported_keys = (
            "text_to_image",
            "image_to_image",
            "aspect_ratio",
            "resolution",
        )

        if not isinstance(raw, list):
            logger.warning("[ImageGen] capability_options 配置格式错误，已按空列表处理")
            raw = []

        capability_alias_map = {
            "文生图": "text_to_image",
            "图生图": "image_to_image",
            "宽高比": "aspect_ratio",
            "分辨率": "resolution",
            # 允许英文值，便于手动配置文件时兼容
            "text_to_image": "text_to_image",
            "image_to_image": "image_to_image",
            "aspect_ratio": "aspect_ratio",
            "resolution": "resolution",
        }

        selected: set[str] = set()
        for item in raw:
            if not isinstance(item, str):
                continue
            key = capability_alias_map.get(item.strip())
            if key:
                selected.add(key)

        return {key: key in selected for key in supported_keys}

    def _clean_base_url(self, url: str) -> str:
        """清理 Base URL，移除末尾的 /v1*"""
        if not url:
            return ""
        url = url.rstrip("/")
        if "/v1" in url:
            url = url.split("/v1", 1)[0]
        return url.rstrip("/")

    def _load_presets(self, presets_config: list[Any]) -> dict[str, Any]:
        """加载预设配置。"""
        presets: dict[str, Any] = {}
        if not isinstance(presets_config, list):
            return presets

        for preset_str in presets_config:
            if isinstance(preset_str, str) and ":" in preset_str:
                name, prompt = preset_str.split(":", 1)
                if name.strip() and prompt.strip():
                    presets[name.strip()] = prompt.strip()
        return presets

    def save_model_setting(self, model: str) -> None:
        """保存模型设置。"""
        self._config.setdefault("generation", {})["model"] = model
        self._config.save_config()

    def save_preset(self, name: str, content: str) -> None:
        """保存预设。"""
        self._plugin_config.presets[name] = content
        self._config["presets"] = [
            f"{k}:{v}" for k, v in self._plugin_config.presets.items()
        ]
        self._config.save_config()

    def delete_preset(self, name: str) -> bool:
        """删除预设，返回是否成功。"""
        if name in self._plugin_config.presets:
            del self._plugin_config.presets[name]
            self._config["presets"] = [
                f"{k}:{v}" for k, v in self._plugin_config.presets.items()
            ]
            self._config.save_config()
            return True
        return False

    # ---------------------- 便捷属性访问 ----------------------
    @property
    def adapter_config(self) -> AdapterConfig | None:
        """获取适配器配置。"""
        return self._plugin_config.adapter_config

    @property
    def presets(self) -> dict[str, Any]:
        """获取预设字典。"""
        return self._plugin_config.presets

    @property
    def enable_llm_tool(self) -> bool:
        """是否启用 LLM 工具。"""
        return self._plugin_config.enable_llm_tool

    @property
    def default_aspect_ratio(self) -> str:
        """默认宽高比。"""
        return self._plugin_config.generation_settings.default_aspect_ratio

    @property
    def default_resolution(self) -> str:
        """默认分辨率。"""
        return self._plugin_config.generation_settings.default_resolution

    @property
    def max_concurrent_tasks(self) -> int:
        """最大并发任务数。"""
        return self._plugin_config.generation_settings.max_concurrent_tasks

    @property
    def show_generation_info(self) -> bool:
        """是否显示生成信息。"""
        return self._plugin_config.generation_settings.show_generation_info

    @property
    def show_model_info(self) -> bool:
        """是否显示模型信息。"""
        return self._plugin_config.generation_settings.show_model_info

    @property
    def usage_settings(self) -> UsageSettings:
        """用户使用限制设置。"""
        return self._plugin_config.usage_settings

    @property
    def cache_settings(self) -> CacheSettings:
        """缓存设置。"""
        return self._plugin_config.cache_settings

    @property
    def obedient_settings(self) -> ObedientSettings:
        return self._plugin_config.obedient_settings


    @property
    def persona_settings(self) -> PersonaSettings:
        return self._plugin_config.persona_settings

    @property
    def safety_audit_settings(self) -> SafetyAuditSettings:
        """安全审核设置。"""
        return self._plugin_config.safety_audit_settings

    # ---------------------- 供应商查询方法 ----------------------
    def has_provider_type(self, adapter_type: AdapterType) -> bool:
        """检查配置中是否包含指定类型的供应商。

        Args:
            adapter_type: 要检查的适配器类型。

        Returns:
            如果配置中包含该类型的供应商则返回 True，否则返回 False。
        """
        return any(cfg.type == adapter_type for cfg in self._all_provider_configs)

    def get_provider_config(self, adapter_type: AdapterType) -> AdapterConfig | None:
        """获取指定类型的供应商配置。

        Args:
            adapter_type: 要获取的适配器类型。

        Returns:
            匹配的供应商配置，如果没有则返回 None。
        """
        for cfg in self._all_provider_configs:
            if cfg.type == adapter_type:
                return cfg
        return None
