# mmseqs2 离线建库与缓存检索

本目录提供 mmseqs2 的 `createdb/search/convertalis` 离线流程，并将中间产物与检索结果缓存到同一目录下，便于多次复用。

## 目录结构（运行后自动生成）

- `mmseqs/db/target_<fasta>_<sha16>/targetDB*`：target 数据库（createdb 输出）
- `mmseqs/cache/run_<key16>/`：一次 query→target 的缓存结果
  - `hits.tsv`：convertalis 输出（默认）
  - `meta.json`：记录参数与命令

## 单次构建 target DB

```bash
python -m mmseqs.build_db \
  --db_root /home/dataset-local/data_local/wengchuangchuang/LLaGO/mmseqs \
  --target_fasta /home/dataset-local/data_local/wengchuangchuang/LLaGO/data/GOdata/data/train_data.fasta
```

## 缓存检索（search + convertalis）

```bash
python -m mmseqs.cached_search \
  --db_root /home/dataset-local/data_local/wengchuangchuang/LLaGO/mmseqs \
  --target_fasta /home/dataset-local/data_local/wengchuangchuang/LLaGO/data/GOdata/data/train_data.fasta \
  --query_fasta /home/dataset-local/data_local/wengchuangchuang/LLaGO/data/GOdata/data/ind_test_data.fasta \
  --threads 16
```

它会输出生成的 `hits.tsv` 路径；同样参数与输入再次运行会直接复用缓存。

