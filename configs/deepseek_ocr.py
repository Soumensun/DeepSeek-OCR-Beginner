import json

class DeepseekOCRConfig:
    """
    Configuration for DeepSeek-OCR model.
    """
    def __init__(self, **kwargs):
        self.language_config = kwargs.pop("language_config", {})
        self.vision_config = kwargs.pop("vision_config", {})
        self.projector_config = kwargs.pop("projector_config", {})
        
        # Set all remaining top-level attributes
        for key, value in kwargs.items():
            setattr(self, key, value)
            
        # Expose language config attributes at the top level for convenience
        for key, value in self.language_config.items():
            if not hasattr(self, key):
                setattr(self, key, value)

    @classmethod
    def from_json(cls, json_path):
        from easydict import EasyDict
        with open(json_path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
        return cls(**EasyDict(config_dict))
