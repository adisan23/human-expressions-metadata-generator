import clip
import torch
from PIL import Image
import cv2

class CLIPDetector:
    def __init__(self, device="cuda"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)

        # Prompts to detect
        self.text_prompts = [
            # Surprise
            "a person scratching their head",       # surprise
            "a person is thinking",                 # surprise
            "a confused person",                    # surprise
            "a shocked face",                       # surprise
            "a person with wide eyes",              # surprise
            "an open mouth in astonishment",        # surprise

            # Anger
            "a person yelling",                     # anger
            "a furious face",                       # anger
            "someone looking angry",                # anger
            "a clenched fist",                      # anger
            "a person gritting their teeth",        # anger
            "furrowed brows and tense face",        # anger

            # Disgust
            "a person with a disgusted expression", # disgust
            "a wrinkled nose",                      # disgust
            "a person grimacing",                   # disgust
            "someone recoiling from a bad smell",   # disgust
            "a person saying 'eww'",                # disgust

            # Sadness
            "a person crying",                      # sadness
            "a sad face",                           # sadness
            "someone looking down",                 # sadness
            "a tearful expression",                 # sadness
            "slumped shoulders",                    # sadness

            # Enjoyment
            "a smiling person",                     # enjoyment
            "a laughing person",                    # enjoyment
            "a person grinning",                    # enjoyment
            "a cheerful face",                      # enjoyment
            "someone enjoying themselves",          # enjoyment

            # Fear
            "a terrified face",                     # fear
            "a person hiding",                      # fear
            "wide eyes and open mouth",             # fear
            "a person looking scared",              # fear
            "someone recoiling from a sudden threat"# fear

            # Neutral
            "a person with a neutral expression",   # neutral
            "a blank face",                         # neutral
            "a person standing still calmly"        # neutral
        ]


        self.text_tokens = clip.tokenize(self.text_prompts).to(self.device)
        with torch.no_grad():
            self.text_features = self.model.encode_text(self.text_tokens)

    def get_description(self, frame):
        # Convert frame to PIL
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        image_input = self.preprocess(pil_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            similarity = (image_features @ self.text_features.T).softmax(dim=-1)
            best_idx = similarity.argmax().item()

        return self.text_prompts[best_idx]
