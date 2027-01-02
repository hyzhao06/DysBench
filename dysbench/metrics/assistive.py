"""Map source labels to assistive tasks."""

import re
import unicodedata

ITALIAN_DIGITS = {"zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove"}
ENGLISH_DIGITS = {"ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE"}
RADIO_ALPHABET = {
    "ALPHA",
    "BRAVO",
    "CHARLIE",
    "DELTA",
    "ECHO",
    "FOXTROT",
    "GOLF",
    "HOTEL",
    "INDIA",
    "JULIET",
    "KILO",
    "LIMA",
    "MIKE",
    "NOVEMBER",
    "OSCAR",
    "PAPA",
    "QUEBEC",
    "ROMEO",
    "SIERRA",
    "TANGO",
    "UNIFORM",
    "VICTOR",
    "WHISKY",
    "WHISKEY",
    "XRAY",
    "X RAY",
    "YANKEE",
    "ZULU",
}


def normalize_reference(value: str) -> str:
    text = unicodedata.normalize("NFKC", value or "").strip().casefold()
    text = text.replace("’", "'").replace("`", "'")
    text = re.sub(r"[^\w']+", " ", text, flags=re.UNICODE)
    return " ".join(text.split())


def classify(dataset: str, native_label: str, reference: str) -> tuple[str | None, str]:
    normalized = normalize_reference(reference)
    if dataset == "cdsd":
        return None, "exclude_cdsd"
    if dataset == "easycall" and native_label == "Command":
        if normalized in ITALIAN_DIGITS:
            return "digit_entry", "easycall_command_digit"
        return "device_command", "easycall_target_command"
    if dataset == "torgo" and native_label == "Short-word Command":
        upper = normalized.upper()
        if upper in ENGLISH_DIGITS:
            return "digit_entry", "torgo_short_command_digit"
        if upper in RADIO_ALPHABET:
            return "spelling_entry", "torgo_short_command_radio_alphabet"
        return "device_command", "torgo_short_control_command"
    if dataset == "uaspeech" and native_label == "Digits":
        return "digit_entry", "uaspeech_digit"
    if dataset == "uaspeech" and native_label == "Radio Alphabet":
        return "spelling_entry", "uaspeech_radio_alphabet"
    if dataset == "uaspeech" and native_label == "Computer Commands":
        return "device_command", "uaspeech_computer_command"
    return None, "exclude_non_assistive_native_label"
