"""
图片处理模块 - 下载、提取、缓存管理
"""

from __future__ import annotations

import hashlib
import os
from typing import TYPE_CHECKING

import astrbot.api.message_components as Comp
from astrbot.api import logger
from astrbot.core.utils.io import download_image_by_url

if TYPE_CHECKING:
    from astrbot.api.event import AstrMessageEvent


class ImageProcessor:
    """图片处理器 - 负责图片下载、提取和缓存管理。"""

    def __init__(self, cache_dir: str, max_image_size_mb: int, max_cache_count: int):
        self._cache_dir = cache_dir
        self._max_image_size_mb = max_image_size_mb
        self._max_cache_count = max_cache_count
        self._ensure_cache_dir()
        self._persona_dir = os.path.join(cache_dir, "persona_refs")
        os.makedirs(self._persona_dir, exist_ok=True)

    def _ensure_cache_dir(self) -> None:
        """确保缓存目录存在。"""
        os.makedirs(self._cache_dir, exist_ok=True)

    def update_settings(
        self, max_image_size_mb: int | None = None, max_cache_count: int | None = None
    ) -> None:
        """更新设置。"""
        if max_image_size_mb is not None:
            self._max_image_size_mb = max_image_size_mb
        if max_cache_count is not None:
            self._max_cache_count = max_cache_count

    @property
    def cache_dir(self) -> str:
        """获取缓存目录路径。"""
        return self._cache_dir

    async def download_image(self, url: str) -> tuple[bytes, str] | None:
        """下载图片并返回二进制数据和 MIME 类型。"""
        try:
            data: bytes | None = None
            if os.path.exists(url) and os.path.isfile(url):
                with open(url, "rb") as f:
                    data = f.read()
            else:
                # 使用插件缓存目录
                file_name = f"ref_{hashlib.md5(url.encode()).hexdigest()[:10]}"
                path = os.path.join(self._cache_dir, file_name)
                path = await download_image_by_url(url, path=path)
                if path:
                    with open(path, "rb") as f:
                        data = f.read()

            if not data:
                return None

            if len(data) > self._max_image_size_mb * 1024 * 1024:
                logger.warning(
                    f"[ImageGen] 图片超过大小限制 ({self._max_image_size_mb}MB)"
                )
                return None

            mime = self._detect_mime_type(data)
            return data, mime
        except Exception as exc:
            logger.error(f"[ImageGen] 获取图片失败 (URL/Path: {url}): {exc}")
        return None

    def _detect_mime_type(self, data: bytes) -> str:
        """检测图片 MIME 类型。"""
        if data.startswith(b"\xff\xd8"):
            return "image/jpeg"
        elif data.startswith(b"GIF"):
            return "image/gif"
        elif data.startswith(b"RIFF") and b"WEBP" in data[:16]:
            return "image/webp"
        return "image/png"

    async def get_avatar(self, user_id: str) -> bytes | None:
        """获取用户头像。"""
        url = f"https://q4.qlogo.cn/headimg_dl?dst_uin={user_id}&spec=640"
        try:
            file_name = f"avatar_{user_id}.jpg"
            path = os.path.join(self._cache_dir, file_name)
            path = await download_image_by_url(url, path=path)
            if path:
                with open(path, "rb") as f:
                    return f.read()
        except Exception as e:
            logger.debug(f"[ImageGen] 获取头像失败 (user_id={user_id}): {e}")
        return None

    async def fetch_images_from_event(
        self, event: AstrMessageEvent
    ) -> list[tuple[bytes, str]]:
        """从消息事件中提取图片（包括直接发送的图片、引用消息中的图片、被@用户的头像）。"""
        images_data: list[tuple[bytes, str]] = []

        if not event.message_obj or not event.message_obj.message:
            return images_data

        # 预扫描：记录引用消息的发送者以及各个 @ 出现次数，用于过滤自动 @
        reply_sender_id = None
        at_counts: dict[str, int] = {}

        for component in event.message_obj.message:
            if isinstance(component, Comp.Reply):
                if hasattr(component, "sender_id") and component.sender_id:
                    reply_sender_id = str(component.sender_id)
            elif isinstance(component, Comp.At):
                if hasattr(component, "qq") and component.qq != "all":
                    uid = str(component.qq)
                    at_counts[uid] = at_counts.get(uid, 0) + 1

        for component in event.message_obj.message:
            try:
                if isinstance(component, Comp.Image):
                    # 处理直接发送的图片
                    url = component.url or component.file
                    if url and (data := await self.download_image(url)):
                        images_data.append(data)
                elif isinstance(component, Comp.Reply):
                    # 处理引用消息中的图片
                    if component.chain:
                        for sub_comp in component.chain:
                            if isinstance(sub_comp, Comp.Image):
                                url = sub_comp.url or sub_comp.file
                                if url and (data := await self.download_image(url)):
                                    images_data.append(data)
                elif isinstance(component, Comp.At):
                    # 处理 @ 用户的头像
                    if hasattr(component, "qq") and component.qq != "all":
                        uid = str(component.qq)
                        # 引用消息带来的单次自动 @ 默认忽略头像，除非用户再次显式 @
                        if reply_sender_id and uid == reply_sender_id:
                            if at_counts.get(uid, 0) == 1:
                                continue
                        self_id = str(event.get_self_id()).strip()
                        # 机器人单次被 @ 多为触发前缀，默认不取机器人头像
                        if self_id and uid == self_id and at_counts.get(uid, 0) == 1:
                            continue
                        if avatar_data := await self.get_avatar(uid):
                            images_data.append((avatar_data, "image/jpeg"))
            except Exception as e:
                logger.error(f"[ImageGen] 提取消息组件图片失败: {e}")
                continue
        return images_data

    async def cleanup_cache(self) -> None:
        """执行缓存清理。"""
        if not os.path.exists(self._cache_dir):
            return

        files = []
        for f in os.listdir(self._cache_dir):
            path = os.path.join(self._cache_dir, f)
            if os.path.isfile(path):
                files.append((path, os.path.getmtime(path)))

        # 按修改时间排序（旧的在前）
        files.sort(key=lambda x: x[1])

        # 按数量清理
        if len(files) > self._max_cache_count:
            to_delete = files[: len(files) - self._max_cache_count]
            deleted_count = 0
            for path, _ in to_delete:
                try:
                    os.remove(path)
                    deleted_count += 1
                except OSError as e:
                    logger.debug(f"[ImageGen] 删除缓存文件失败: {path} - {e}")
            logger.info(
                f"[ImageGen] 已清理 {deleted_count}/{len(to_delete)} 个旧缓存文件 (按数量)"
            )

    def save_generated_image(self, task_id: str, img_bytes: bytes) -> str | None:
        """保存生成的图片到缓存目录，返回文件路径。"""
        try:
            import time

            file_name = f"gen_{task_id}_{int(time.time())}_{hashlib.md5(img_bytes).hexdigest()[:6]}.png"
            file_path = os.path.join(self._cache_dir, file_name)
            with open(file_path, "wb") as f:
                f.write(img_bytes)
            return file_path
        except Exception as exc:
            logger.error(f"[ImageGen] 保存图片失败: {exc}")
            return None

    def get_persona_ref_paths(self) -> list[str]:
        """获取自拍形象图路径。"""
        if not os.path.exists(self._persona_dir):
            return []
    
        paths = []
        for name in os.listdir(self._persona_dir):
            path = os.path.join(self._persona_dir, name)
            if os.path.isfile(path):
                paths.append(path)
        paths.sort()
        return paths
    
    
    async def load_persona_refs(self) -> list[tuple[bytes, str]]:
        """加载自拍形象图。"""
        result: list[tuple[bytes, str]] = []
        for path in self.get_persona_ref_paths():
            try:
                with open(path, "rb") as f:
                    data = f.read()
                if data:
                    result.append((data, self._detect_mime_type(data)))
            except Exception as exc:
                logger.error(f"[ImageGen] 加载自拍形象图失败: {path} - {exc}")
        return result
    
    
    async def add_persona_refs_from_event(self, event: AstrMessageEvent) -> int:
        """从当前消息/引用中添加自拍形象图。"""
        images = await self.fetch_images_from_event(event)
        if not images:
            return 0
    
        count = 0
        import time
    
        for data, mime in images:
            try:
                suffix = "jpg"
                if mime == "image/png":
                    suffix = "png"
                elif mime == "image/webp":
                    suffix = "webp"
    
                file_name = (
                    f"persona_{int(time.time())}_{hashlib.md5(data).hexdigest()[:8]}.{suffix}"
                )
                path = os.path.join(self._persona_dir, file_name)
                with open(path, "wb") as f:
                    f.write(data)
                count += 1
            except Exception as exc:
                logger.error(f"[ImageGen] 保存自拍形象图失败: {exc}")
    
        return count
    
    
    def clear_persona_refs(self) -> int:
        """清除所有自拍形象图。"""
        count = 0
        for path in self.get_persona_ref_paths():
            try:
                os.remove(path)
                count += 1
            except OSError as exc:
                logger.error(f"[ImageGen] 删除自拍形象图失败: {path} - {exc}")
        return count
        
        