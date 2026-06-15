# FADD TCGA/GTEx Split Violin Plot

这个项目使用 UCSC Xena / `xenaPython` 查询 Toil TCGA/TARGET/GTEx 中的 FADD 表达数据，并生成接近 GEPIA 风格的 pan-cancer split violin plot。

## 数据源

- Hub: `https://toil.xenahubs.net`
- Expression dataset: `TcgaTargetGtex_rsem_gene_tpm`
- Phenotype dataset: `TcgaTargetGTEX_phenotype.txt`
- Category dataset: `TCGA_GTEX_category.txt`

Xena 表达矩阵中的值按 `log2(tpm + 0.001)` 存储。脚本会转换为：

```python
tpm = 2 ** value - 0.001
tpm[tpm < 0] = 0
expression = log2(tpm + 1)
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行

```bash
python scripts/plot_fadd_split_violin.py
```

脚本会自动创建 `data/` 和 `results/`。如果 `data/FADD_xena_raw.csv` 已存在，默认优先读取本地缓存，不重复请求 Xena。

交互式 HTML 由 Plotly 生成。PNG/PDF/SVG 静态文件会优先用 matplotlib 按同一份 long table 生成。脚本还会输出 `FADD_split_violin_ai_editable.svg`，其中文字保留为 SVG `<text>` 元素，便于在 Adobe Illustrator 中继续编辑。

如需强制重新联网请求：

```bash
python scripts/plot_fadd_split_violin.py --force-fetch
```

## 输出文件

- `data/FADD_xena_raw.csv`
- `data/FADD_split_violin_long_table.csv`
- `data/FADD_split_violin_summary.csv`
- `results/FADD_split_violin.html`
- `results/FADD_split_violin.pdf`
- `results/FADD_split_violin.png`
- `results/FADD_split_violin.svg`
- `results/FADD_split_violin_ai_editable.svg`

## Normal 匹配

`scripts/plot_fadd_split_violin.py` 中的 `cancer_to_normal_site` 字典控制 TCGA 癌种与 GTEx/TCGA normal `primary_site` 的匹配关系。例如：

```python
"GBM": "Brain",
"LGG": "Brain",
"LUAD": "Lung",
"BRCA": "Breast",
```

如果某个癌种没有匹配到 normal 样本，脚本会保留 Tumor 小提琴，summary 表中 `normal_n = 0`，显著性标记为 `-`。
