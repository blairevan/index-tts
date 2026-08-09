import os
from huggingface_hub import hf_hub_download


def load_custom_model_from_hf(repo_id, model_filename="pytorch_model.bin", config_filename="config.yml"):
    os.makedirs("./checkpoints", exist_ok=True)
    try:
        model_path = hf_hub_download(repo_id=repo_id, filename=model_filename, cache_dir="./checkpoints", local_files_only=True)
    except Exception as e:
        raise FileNotFoundError(
            f">> [错误] 本地模型文件未找到: {repo_id}/{model_filename}\n"
            f">> 默认强制离线运行，禁止联网请求。请先手动下载该模型保存至 ./checkpoints 后重试。"
        ) from e
    if config_filename is None:
        return model_path
    try:
        config_path = hf_hub_download(repo_id=repo_id, filename=config_filename, cache_dir="./checkpoints", local_files_only=True)
    except Exception as e:
        raise FileNotFoundError(
            f">> [错误] 本地配置文件未找到: {repo_id}/{config_filename}\n"
            f">> 默认强制离线运行，禁止联网请求。请先手动下载该配置文件保存至 ./checkpoints 后重试。"
        ) from e

    return model_path, config_path
