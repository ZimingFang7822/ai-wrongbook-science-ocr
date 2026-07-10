def normalize_ocr_device(device: str | None) -> str | None:
    if device is None:
        return None
    normalized = str(device).strip().lower()
    if normalized in {"", "auto", "default"}:
        return None
    return normalized


def build_paddle_runtime_kwargs(
    device: str | None,
    enable_hpi: bool | None = None,
) -> dict:
    kwargs: dict = {}
    normalized_device = normalize_ocr_device(device)
    if normalized_device is not None:
        kwargs["device"] = normalized_device
    if enable_hpi is not None:
        kwargs["enable_hpi"] = enable_hpi
    return kwargs
