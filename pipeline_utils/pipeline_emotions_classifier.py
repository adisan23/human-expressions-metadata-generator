from enum import Enum
import re
from mediapipe_utils.mediapipe_gestures_analyser import (
    Gestures,
    mediapipe_gestures_analyser_format_gestures_to_text
)

from llama_utils.llama_prompt_reasoner import llama_contextual_reasoning

class EkmanEmotions(Enum):
    '''
    Ekman's Basic Emotions enumeration
    '''
    ANGER = "anger"
    SURPRISE = "surprise"
    DISGUST = "disgust"
    ENJOYMENT = "enjoyment"
    FEAR = "fear"
    SADNESS = "sadness"
    NEUTRAL = "neutral"

#Emotion Classifier Functions

def pipeline_emotions_classify_anger(gestures, caption):
    caption = caption.lower()
    if re.search(r"angry|mad|frown|yell|aggressive|arguing|furious|clenched", caption):
        return EkmanEmotions.ANGER
    if gestures.get(Gestures.ONE_HAND_RAISED) or gestures.get(Gestures.BOTH_HANDS_RAISED):
        return EkmanEmotions.ANGER

def pipeline_emotions_classify_surprise(gestures, caption):
    if gestures.get(Gestures.SCRATCHING_HEAD):
        return EkmanEmotions.SURPRISE
    caption = caption.lower()
    if re.search(r"scratching|thinking|confused|surprise|shocked|astonished|wide eyes", caption):
        return EkmanEmotions.SURPRISE

def pipeline_emotions_classify_disgust(gestures, caption):
    caption = caption.lower()
    if re.search(r"disgust|grimace|recoil(?:ing)?|dislike", caption):
        return EkmanEmotions.DISGUST

def pipeline_emotions_classify_enjoyment(gestures, caption):
    caption = caption.lower()
    if re.search(r"smile|laugh|happy|grin|cheerful|enjoying", caption):
        return EkmanEmotions.ENJOYMENT

def pipeline_emotions_classify_fear(gestures, caption):
    caption = caption.lower()
    if re.search(r"scared|afraid|fear|startled|hiding|terrified|panic", caption):
        return EkmanEmotions.FEAR
    if gestures.get(Gestures.MOUTH_OPEN):
        return EkmanEmotions.FEAR

def pipeline_emotions_classify_sadness(gestures, caption, use_llm=True):
    caption = caption.lower()
    if re.search(r"sad|cry|tear|depress|hurt|upset|disappointed", caption):
        return EkmanEmotions.SADNESS
    
def parse_llama_response(response):
    lines = response.splitlines()
    parsed = {"reason": "", "emotions": [], "scenario": ""}
    for line in lines:
        if line.startswith("Reason:"):
            parsed["reason"] = line[len("Reason:"):].strip()
        elif line.startswith("Emotions:"):
            parsed["emotions"] = [e.strip().lower() for e in line[len("Emotions:"):].split(",")]
        elif line.startswith("Scenario:"):
            parsed["scenario"] = line[len("Scenario:"):].strip()
    return parsed


def pipeline_emotions_classifier_classify_all(gestures, clip_caption):
    """
    Return all matching emotions.
    """
    candidates = []

    classifiers = [
        pipeline_emotions_classify_anger,
        pipeline_emotions_classify_surprise,
        pipeline_emotions_classify_disgust,
        pipeline_emotions_classify_enjoyment,
        pipeline_emotions_classify_fear,
        pipeline_emotions_classify_sadness,
    ]

    for classify_fn in classifiers:
        result = classify_fn(gestures, clip_caption)
        if result and result not in candidates:
            candidates.append(result)

    if not candidates:
        candidates.append(EkmanEmotions.NEUTRAL)

    return candidates

def pipeline_emotions_classifier_classify(gestures, clip_caption, use_llm=True):

    if use_llm:
        gesture_text = mediapipe_gestures_analyser_format_gestures_to_text(gestures)
        llama_response = llama_contextual_reasoning(gesture_text, clip_caption)
        parsed = parse_llama_response(llama_response)
        print("[LLM Reasoning]\n", llama_response)
        
       
        if parsed["emotions"]:
            try:
                # Convert to enum
                return [EkmanEmotions[e.upper()] for e in parsed["emotions"] if e.upper() in EkmanEmotions.__members__]
            except Exception as e:
                print("Error parsing llama emotion:", e)

    # fallback to rules
    return pipeline_emotions_classifier_classify_all(gestures, clip_caption)


