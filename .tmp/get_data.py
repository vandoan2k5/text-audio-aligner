from huggingface_hub import snapshot_download

repo_id = "neuphonic/emilia-yodas-english-neucodec"
local_dir = "./data"

snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    local_dir=local_dir,
    local_dir_use_symlinks=False # Thiết lập False để tải tệp thật thay vì symlink
)