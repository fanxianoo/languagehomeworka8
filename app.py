import os
import re

import streamlit as st
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / ".cache"
HF_HOME = CACHE_DIR / "hf"
HF_HOME.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_HOME))
if os.getenv("USE_HF_MIRROR", "").strip().lower() in {"1", "true", "yes", "on"}:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def _normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


@st.cache_resource(show_spinner=False)
def _get_translator(model_name: str, offline: bool):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

    load_kwargs = {"local_files_only": offline} if offline else {}
    tokenizer = AutoTokenizer.from_pretrained(model_name, **load_kwargs)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, **load_kwargs)

    try:
        return pipeline("translation_en_to_zh", model=model, tokenizer=tokenizer, device=-1)
    except Exception:
        return pipeline("translation", model=model, tokenizer=tokenizer, device=-1)


def nmt_translate_en2zh(text: str) -> str:
    text = _normalize_spaces(text)
    if not text:
        return ""

    model_name = os.getenv("MT_MODEL", "Helsinki-NLP/opus-mt-en-zh")
    offline = os.getenv("HF_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}
    translator = _get_translator(model_name=model_name, offline=offline)
    result = translator(text, max_length=256)
    if not result:
        return ""
    return (result[0].get("translation_text") or "").strip()


def rule_based_word_by_word_translate(text: str, dictionary: dict[str, str]) -> str:
    text = _normalize_spaces(text)
    if not text:
        return ""

    tokens = text.split(" ")
    translated_tokens: list[str] = []

    for token in tokens:
        match = re.match(r"^([\"'(\[]*)(.*?)([\"')\].,!?;:]*)$", token)
        if not match:
            translated_tokens.append(token)
            continue

        prefix, core, suffix = match.groups()
        core_lower = core.lower()
        translated_core = dictionary.get(core_lower, core)
        translated_tokens.append(f"{prefix}{translated_core}{suffix}")

    return " ".join(translated_tokens)


def zh_tokenize_for_bleu(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    if re.search(r"\s", text):
        return [t for t in re.split(r"\s+", text) if t]
    return [ch for ch in text if not ch.isspace()]


def compute_bleu(reference_zh: str, candidate_zh: str) -> float:
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    ref_tokens = zh_tokenize_for_bleu(reference_zh)
    cand_tokens = zh_tokenize_for_bleu(candidate_zh)
    if not ref_tokens or not cand_tokens:
        return 0.0

    smoothing = SmoothingFunction().method1
    return float(
        sentence_bleu(
            [ref_tokens],
            cand_tokens,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoothing,
        )
    )


def main():
    st.set_page_config(page_title="机器翻译实验：NMT / 规则 / BLEU", layout="wide")
    st.title("交互式机器翻译应用（Streamlit + transformers + nltk）")

    tab1, tab2, tab3 = st.tabs(["① 神经机器翻译（NMT）", "② 规则直译对比", "③ BLEU 自动评测"])

    with tab1:
        st.subheader("神经机器翻译：英文 → 中文")
        st.caption(
            "如果网络无法访问 Hugging Face，可先离线下载模型到本地并设置环境变量 MT_MODEL 指向该目录；"
            "或配置代理/镜像后再运行。"
        )
        en_text = st.text_area("输入英文句子", placeholder="e.g., I love natural language processing.", height=120)
        col_a, col_b = st.columns([1, 3])
        with col_a:
            do_translate = st.button("开始翻译", type="primary", use_container_width=True)
        with col_b:
            st.caption("首次运行会下载模型并加载到内存，耗时取决于网络与设备。")

        if do_translate:
            try:
                with st.spinner("正在加载模型并生成译文..."):
                    zh = nmt_translate_en2zh(en_text)
                if zh:
                    st.success("中文译文")
                    st.write(zh)
                    st.session_state["last_nmt_candidate"] = zh
                else:
                    st.warning("请输入英文句子后再翻译。")
            except OSError as e:
                st.error(
                    "模型加载失败：当前环境无法从 Hugging Face 下载模型，且本地缓存中也没有该模型。"
                )
                st.code(str(e))

    with tab2:
        st.subheader("NMT 译文 vs 逐词直译（基于规则的简化模拟）")
        st.write("逐词直译规则：按空格分词 → 查英汉词典 → 未命中词保留英文。")

        dictionary = {
            "i": "我",
            "you": "你",
            "he": "他",
            "she": "她",
            "we": "我们",
            "they": "他们",
            "am": "是",
            "are": "是",
            "is": "是",
            "love": "爱",
            "like": "喜欢",
            "study": "学习",
            "learning": "学习",
            "natural": "自然",
            "language": "语言",
            "processing": "处理",
            "machine": "机器",
            "translation": "翻译",
            "today": "今天",
            "tomorrow": "明天",
            "good": "好",
            "bad": "坏",
            "very": "非常",
        }

        en_compare = st.text_area("输入英文句子（空格分词更符合该规则模拟）", height=120, key="tab2_en")
        do_compare = st.button("生成对比结果", use_container_width=True)

        if do_compare:
            try:
                with st.spinner("正在生成 NMT 译文..."):
                    nmt_zh = nmt_translate_en2zh(en_compare)
            except OSError:
                nmt_zh = ""
            rule_zh = rule_based_word_by_word_translate(en_compare, dictionary)

            left, right = st.columns(2)
            with left:
                st.markdown("### NMT 译文（transformers）")
                st.write(nmt_zh if nmt_zh else "（无输出）")
            with right:
                st.markdown("### 逐词直译（规则模拟）")
                st.write(rule_zh if rule_zh else "（无输出）")

    with tab3:
        st.subheader("BLEU 自动评测（nltk.translate.bleu_score）")
        st.write(
            "BLEU 是一种自动指标，用于衡量候选译文与参考译文在 n-gram 层面的重合程度。"
            "通常取值范围为 0 到 1，数值越大表示与参考译文越接近。"
        )

        src = st.text_area("① 待翻译英文原文（Source）", height=90, key="bleu_src")
        ref = st.text_area("② 标准中文参考译文（Reference）", height=90, key="bleu_ref")

        if "bleu_cand" not in st.session_state:
            st.session_state["bleu_cand"] = st.session_state.get("last_nmt_candidate", "")

        cand = st.text_area("③ 候选译文（Candidate）", height=90, key="bleu_cand")

        col1, col2 = st.columns(2)
        with col1:
            gen_cand = st.button("用 NMT 生成 Candidate", type="primary", use_container_width=True)
        with col2:
            score_btn = st.button("计算 BLEU", use_container_width=True)

        if gen_cand:
            try:
                with st.spinner("正在生成候选译文..."):
                    st.session_state["bleu_cand"] = nmt_translate_en2zh(src)
                st.rerun()
            except OSError as e:
                st.error("候选译文生成失败：NMT 模型未能加载（多为网络无法访问 Hugging Face 或本地无缓存）。")
                st.code(str(e))

        if score_btn:
            score = compute_bleu(ref, cand)
            st.metric("BLEU 得分", f"{score:.4f}")
            st.info(
                "解释：BLEU 越高，表示候选译文与参考译文在词/字序列的局部片段上越一致。"
                "但 BLEU 并不等价于“语义完全正确”，不同的合理译法也可能得到较低分。"
                "此外，本示例对中文采用“有空格则按空格分词，否则按字符切分”的简化分词策略，分数会受分词方式影响。"
            )


if __name__ == "__main__":
    main()
