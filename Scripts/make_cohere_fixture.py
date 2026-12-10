"""Generates MLXTranscription's offline fixtures: what Hugging Face `tokenizers` makes of the
pinned Cohere Transcribe 2 Nano checkpoint's tokenizer, which the Swift `CohereTokenizer` must
match id for id. nativ-community/cohere-transcribe-2.0-nano-8bit @ 799ef690.

- Fixtures/checkpoint/: the checkpoint's small files, byte for byte (config.json,
  processor_config.json, tokenizer.json), which the config and tokenizer tests read.
- Fixtures/python/tokenizer.json: a corpus in the model's 14 languages and edge cases (byte
  fallback, compatibility forms the precompiled map rewrites, spacing), each line with its ids
  (no special tokens added) and the decode of those ids; and the prompt's tag ids.

The corpus is written here, not taken from a dataset: no recording or transcript of a person
is committed.

Run from the repo root:
  uv run --python 3.12 --with 'tokenizers==0.22.1' --with 'huggingface_hub==1.2.1' \
    python Scripts/make_cohere_fixture.py
"""
import json
import os
import shutil

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

REPO = "nativ-community/cohere-transcribe-2.0-nano-8bit"
REVISION = "799ef690ef530fe42b00cbe07d6eb3a401498cc8"
ROOT = "Tests/MLXTranscriptionTests/Fixtures"

CORPUS = [
    # English
    "The quarterly numbers came in higher than we expected.",
    "Well, I mean, it's... it's not what we agreed on, is it?",
    "Call me back at 555-0142 before 6:30 p.m., OK?",
    # The charsmap turns "´" into a space and a combining accent.
    "I don´t know, it´s señor Ñuñez¨s.",
    # French
    "Nous avons décidé de reporter la réunion à jeudi prochain.",
    "C'est l'été : où êtes-vous allés ? À Noël, chez grand-mère.",
    # German
    "Die Straße war gesperrt, deshalb kamen wir zu spät.",
    "Größere Änderungen übernehmen wir erst im März.",
    # Spanish
    "¿Dónde está la estación? Mañana salimos a las ocho.",
    # Italian
    "Perché non ci vediamo più tardi in città?",
    # Portuguese
    "A reunião foi adiada porque ninguém confirmou a presença.",
    # Dutch
    "We hebben het rapport gisteren naar de klant gestuurd.",
    # Polish
    "Zażółć gęślą jaźń, powiedział i wyszedł z pokoju.",
    # Greek
    "Η συνάντηση μεταφέρθηκε για την επόμενη Τρίτη.",
    # Arabic
    "تم تأجيل الاجتماع إلى يوم الخميس القادم.",
    # Vietnamese
    "Chúng tôi đã gửi báo cáo cho khách hàng hôm qua.",
    # Korean
    "회의는 다음 주 목요일로 연기되었습니다.",
    # Japanese
    "会議は来週の木曜日に延期されました。",
    "ありがとうございます、また明日。",
    "今日は2026年です。",
    # Chinese, with a Latin word inside
    "我们用Cadence开会。",
    # Chinese
    "会议推迟到下周四举行。",
    "我们昨天把报告发给了客户。",
    # Words the aligner encodes: case-folded, punctuation gone.
    "the quarterly numbers came in higher than we expected",
    "c est l été où êtes vous allés",
    "größere änderungen",
    "3.5",
    # Byte fallback and compatibility forms.
    "Thanks 👍🏽 see you 🎉",
    "ﬁnancial ﬂow Ⅻ ①②③ ㎏ ＡＢＣ　１２３",
    "naïve vs naïve, café vs café",
    " non-breaking space\tand\ttabs",
    "  leading and trailing  ",
    "double  space",
    "x",
    "",
    "ʻokina ŋ ǂ ʘ 𝔘𝔫𝔦𝔠𝔬𝔡𝔢",
    "emoji alone 🤖",
]

TAGS = [
    "startofcontext", "startoftranscript", "pnc", "verbatim", "clean", "unklang",
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
]


def main():
    os.makedirs(f"{ROOT}/checkpoint", exist_ok=True)
    os.makedirs(f"{ROOT}/python", exist_ok=True)
    for name in ["config.json", "processor_config.json", "tokenizer.json"]:
        path = hf_hub_download(REPO, name, revision=REVISION)
        shutil.copyfile(path, f"{ROOT}/checkpoint/{name}")

    tokenizer = Tokenizer.from_file(f"{ROOT}/checkpoint/tokenizer.json")
    lines = []
    for text in CORPUS:
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        lines.append({
            "text": text,
            "ids": ids,
            "decoded": tokenizer.decode(ids, skip_special_tokens=True),
        })
    tags = {tag: tokenizer.token_to_id(f"<|{tag}|>") for tag in TAGS}
    # A prompt and a transcript, decoded with and without its special tokens.
    sample = lines[0]["ids"]
    prompt = [tags["startofcontext"], tags["startoftranscript"], tags["en"]]
    special = {
        "ids": prompt + sample,
        "skipped": tokenizer.decode(prompt + sample, skip_special_tokens=True),
        "kept": tokenizer.decode(prompt + sample, skip_special_tokens=False),
    }
    with open(f"{ROOT}/python/tokenizer.json", "w", encoding="utf-8") as out:
        json.dump({"lines": lines, "tags": tags, "special": special}, out, ensure_ascii=False,
                  indent=1)
    print(f"{len(lines)} lines")


if __name__ == "__main__":
    main()
