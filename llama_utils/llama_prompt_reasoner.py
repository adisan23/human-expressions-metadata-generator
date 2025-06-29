import ollama

def llama_contextual_reasoning(gesture_text, clip_caption):
    
    print("llama called")

    prompt = f"""
    A person is being analyzed through computer vision. Their body gesture is: "{gesture_text}", and the scene is described as: "{clip_caption}".

    Your tasks:

    1. Briefly describe what might be happening in natural language (e.g. "The person seems to be startled by something").
    2. Based on Ekman's emotion theory, list the most likely emotions: choose from anger, surprise, disgust, enjoyment, fear, sadness, or neutral (and no other emotion except from this list can be named!). You may list multiple if justified.
    3. Optionally, suggest a likely scenario type (e.g., argument, reaction to news, fear response).

    Respond using this format exactly:
    Reason: ...
    Emotions: ...
    Scenario: ...
    """

    response = ollama.chat(model='llama3', messages=[
            {"role": "user", "content": prompt}
    ])

    return response['message']['content']