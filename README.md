# 机器翻译实验（Streamlit）

包含三部分：神经机器翻译（NMT）、规则直译对比、BLEU 自动评测。

## 在线使用（Streamlit Community Cloud）

1. 将本目录作为一个独立仓库推到 GitHub（仓库根目录包含 `app.py`）。
2. 打开 https://streamlit.io/cloud ，选择该仓库并部署。
3. 部署成功后会得到一个公开链接，其他人无需你本机开机即可直接访问。

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 模型下载与缓存

- 默认使用 `Helsinki-NLP/opus-mt-en-zh`，首次运行会自动下载到 Hugging Face 缓存目录，后续无需重复下载。
- 如需固定模型或切换到本地目录，可设置环境变量 `MT_MODEL`（Streamlit Cloud 的 Secrets/Environment 里可配置）。
