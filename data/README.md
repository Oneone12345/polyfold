# 数据来源与字段说明

所有文件均从公开仓库直接下载，未经二次加工。原始文件保持只读，清洗在 `polyfold/realdata.py` 里做，不覆盖源文件。

| 文件 | 内容 | 行数 | 大小 | 来源 |
|---|---|---|---|---|
| `polybench_Tg.csv` | 实验玻璃化转变温度 | 7,367 | 0.53 MB | [rlearsch/PolymerBenchmark2026](https://github.com/rlearsch/PolymerBenchmark2026) |
| `polybench_legacy_train.csv` | 电子亲和能（DFT） | 5,855 | 0.33 MB | 同上 |
| `polybench_chemprop.csv` | 共聚物 EA/IP（交替/无规/嵌段） | 42,966 | 6.47 MB | 同上 |
| `PI1M_v2.csv` | 无标签聚合物 SMILES 语料（含 SA Score） | 995,799 | 62.78 MB | [RUIMINMA1996/PI1M](https://github.com/RUIMINMA1996/PI1M)（MIT） |

## 字段

**polybench_Tg.csv**：`smiles`（含两个 `[*]` 端口的重复单元 SMILES）、`Tg_K`（**开尔文**，范围 134.15–768.15）。

**polybench_legacy_train.csv**：`SMILES`、`EA (eV)`。

**polybench_chemprop.csv**：`poly_id`、`poly_type`（alternating / random / block）、`comp`、`fracA`、`fracB`、`EA (eV)`、`IP (eV)`、`EA vs SHE (eV)`、`IP vs SHE (eV)`、`monoA`、`monoB`。

**PI1M_v2.csv**：`SMILES`、`SA Score`（合成可及性评分）。无性质标签，只能用于自监督预训练。

## 数据的三处已知缺陷

1. **没有聚合度/分子量**。Tg 表只有结构和值，Fox–Flory 的 `1/n` 项在真实数据上不可用。
2. **没有测量方法**（DSC / DMA / 计算值），不同方法系统偏差可达 10 K。
3. **已被上游去重合并**。7,367 条对应 7,367 个唯一 canonical SMILES，零重复测量，因此无法从数据本身估计噪声地板。

## 下载方式（网络受限时可用）

`raw.githubusercontent.com` 与 `cdn.jsdelivr.net` 在本地网络下 SSL 握手失败，实际可用的是：

- 小文件：`api.github.com/repos/{owner}/{repo}/contents/{path}` + header `Accept: application/vnd.github.raw`
- 大文件：`https://ghfast.top/https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}`

注意 PI1M 仓库默认分支是 **master** 而不是 main，用 main 会 404。
