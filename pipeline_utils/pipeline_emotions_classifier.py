#Emotions classifier - using Ekman's Basic Emotions

from enum import Enum

import re

from mediapipe_utils.mediapipe_gestures_analyser import Gestures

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

def pipeline_emotions_classifier_classify(gestures, clip_caption):
    """
    Classify emotion based on gestures and clip caption.
    """

    if gestures.get(Gestures.SCRATCHING_HEAD):
        return EkmanEmotions.SURPRISE


    caption = clip_caption.lower()

    if re.search(r"scratching|thinking|confused", caption):
        return EkmanEmotions.SURPRISE


    return EkmanEmotions.NEUTRAL