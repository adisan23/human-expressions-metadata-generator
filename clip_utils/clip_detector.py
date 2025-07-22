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
            "a person looking surprised",

            # Anger
            "a person looking angry",

            # Disgust
            "a person looking disgusted",

            # Sadness
            "a person looking sad",

            # Enjoyment / Happiness
            "a person looking happy",

            # Fear
            "a person looking afraid",

            # Netural
            "a person showing no emotion"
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
