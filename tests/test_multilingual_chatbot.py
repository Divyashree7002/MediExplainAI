import os
import sys
import pandas as pd
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from services.multilingual_service import detect_language, get_voice_code, LANGUAGE_REGISTRY
from services.chat_service import generate_chat_response

def test_language_detection():
    print("[1/5] Testing Multilingual Language Detection...")
    samples = {
        "English": "What does my hemoglobin level indicate?",
        "Tamil": "எனது ஹீமோகுளோபின் அளவு குறைவாக உள்ளதா?",
        "Hindi": "मेरी रक्त रिपोर्ट में असामान्य क्या है?",
        "Telugu": "నా రక్త పరీక్ష ఫలితాలను వివరించండి",
        "Spanish": "¿Qué significa mi nivel de glucosa en sangre?",
        "French": "Que signifie ce résultat d'analyse de sang?",
        "German": "Was bedeutet mein Blutzuckerwert?",
        "Russian": "Что означают результаты анализа крови?",
        "Arabic": "ماذا تعني نتائج فحص الدم؟",
        "Bengali": "আমার রক্তের রিপোর্ট ব্যাখ্যা করুন"
    }
    for expected_lang, text in samples.items():
        detected = detect_language(text)
        print(f"  • Expected: {expected_lang:10} | Detected: {detected:10} | Text: {text[:35]}...")
        assert detected == expected_lang, f"Detection mismatch for {expected_lang}: got {detected}"
    print("  ✓ Language detection passed for all sample scripts.")

def test_emergency_interceptor():
    print("\n[2/5] Testing Medical Emergency Symptom Interceptor...")
    emergency_queries = [
        ("I have severe chest pain and can't breathe", "English"),
        ("எனக்கு கடுமையான நெஞ்சு வலி உள்ளது", "Tamil"),
        ("मुझे सीने में तेज दर्द है और सांस नहीं आ रही", "Hindi")
    ]
    for q, lang in emergency_queries:
        resp, sources, mode = generate_chat_response(q, None, [], language=lang)
        print(f"  • Query: '{q[:35]}...' -> Mode: '{mode}'")
        assert "Emergency" in mode or "Safety" in mode, f"Expected emergency interceptor, got: {mode}"
        assert any(term in resp for term in ["112", "911", "108", "Emergency", "அவசர", "आपातकालीन", "ambulance"]), f"Expected emergency hotline in response"
    print("  ✓ Emergency symptom interceptor successfully triggers and directs patients to emergency hotlines.")

def test_context_aware_chat():
    print("\n[3/5] Testing Context-Aware Chatbot with Lab Report Data...")
    sample_df = pd.DataFrame([
        {"test_name": "Hemoglobin", "value": 9.2, "unit": "g/dL", "ref_min": 13.0, "ref_max": 17.0, "status": "Low"},
        {"test_name": "Fasting Blood Glucose", "value": 142.0, "unit": "mg/dL", "ref_min": 70.0, "ref_max": 99.0, "status": "High"},
        {"test_name": "Total Cholesterol", "value": 185.0, "unit": "mg/dL", "ref_min": 125.0, "ref_max": 200.0, "status": "Normal"}
    ])
    
    # Query 1: Specific test
    q1 = "What does my hemoglobin result mean?"
    resp1, sources1, mode1 = generate_chat_response(q1, sample_df, [], language="English")
    print(f"  • Query: '{q1}'")
    print(f"    Mode: {mode1} | Sources: {len(sources1)}")
    assert "9.2" in resp1 or "Hemoglobin" in resp1, "Hemoglobin test value should be referenced in response"
    assert "g/dL" in resp1 or "reference" in resp1.lower(), "Units or reference context should be present"
    print("    Excerpt:", resp1[:120].replace("\n", " "), "...")

    # Query 2: Abnormal results explanation
    q2 = "Explain my abnormal results"
    resp2, sources2, mode2 = generate_chat_response(q2, sample_df, [], language="English")
    print(f"  • Query: '{q2}'")
    print(f"    Mode: {mode2} | Sources: {len(sources2)}")
    assert "Hemoglobin" in resp2 or "Glucose" in resp2 or "abnormal" in resp2.lower(), "Should mention abnormal tests"
    print("    Excerpt:", resp2[:120].replace("\n", " "), "...")

    print("  ✓ Context-aware lab test grounding passed.")

def test_multilingual_responses():
    print("\n[4/5] Testing Multilingual Chat Responses (Tamil, Hindi, Spanish)...")
    sample_df = pd.DataFrame([
        {"test_name": "Hemoglobin", "value": 10.5, "unit": "g/dL", "ref_min": 12.0, "ref_max": 16.0, "status": "Low"}
    ])

    # Tamil query
    resp_ta, _, _ = generate_chat_response("ஹீமோகுளோபின் சோதனை பற்றி விளக்குக", sample_df, [], language="Auto")
    print("  • Tamil response generated (length:", len(resp_ta), "chars)")
    assert any(char in resp_ta for char in ["ஹீ", "ரத்", "மரு", "அள"]), "Response should contain Tamil characters"

    # Hindi query
    resp_hi, _, _ = generate_chat_response("मेरी रिपोर्ट के बारे में बताएं", sample_df, [], language="Hindi")
    print("  • Hindi response generated (length:", len(resp_hi), "chars)")
    assert any(char in resp_hi for char in ["रक्त", "हीमोग्लोबिन", "रिपोर्ट", "स्तर"]), "Response should contain Hindi characters"

    # Spanish query
    resp_es, _, _ = generate_chat_response("¿Qué significa mi hemoglobina?", sample_df, [], language="Spanish")
    print("  • Spanish response generated (length:", len(resp_es), "chars)")
    assert any(term in resp_es.lower() for term in ["hemoglobina", "sangre", "nivel", "rango", "médico"]), "Response should contain Spanish terminology"

    print("  ✓ Multilingual responses generated successfully.")

def test_speech_codes():
    print("\n[5/5] Testing Voice Synthesis Speech Codes (BCP-47)...")
    for lang, data in LANGUAGE_REGISTRY.items():
        vcode = get_voice_code(lang)
        assert len(vcode) >= 5 and "-" in vcode, f"Invalid BCP-47 voice code {vcode} for {lang}"
    print(f"  ✓ Verified valid BCP-47 speech codes for all {len(LANGUAGE_REGISTRY)} languages.")

if __name__ == "__main__":
    test_language_detection()
    test_emergency_interceptor()
    test_context_aware_chat()
    test_multilingual_responses()
    test_speech_codes()
    print("\n🎉 ALL MULTILINGUAL CHATBOT TESTS PASSED WITH 100% SUCCESS!")
