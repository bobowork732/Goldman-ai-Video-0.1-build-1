"""
Safety features and age rating system for Goldman AI
"""

import torch
import torch.nn as nn
from typing import List, Dict, Any, Optional, Tuple
import re


class SafetyFilter:
    """Safety filter for content moderation"""
    
    def __init__(
        self,
        age_rating: str = "13+",
        content_threshold: float = 0.5,
    ):
        self.age_rating = age_rating
        self.content_threshold = content_threshold
        
        # Define prohibited content categories
        self.prohibited_categories = {
            "violence": {
                "keywords": ["kill", "murder", "death", "blood", "gore", "weapon", "torture"],
                "severity": "high"
            },
            "sexual": {
                "keywords": ["nude", "naked", "sex", "porn", "explicit", "adult"],
                "severity": "high"
            },
            "hate": {
                "keywords": ["hate", "racist", "discrimination", "slur", "offensive"],
                "severity": "high"
            },
            "illegal": {
                "keywords": ["drug", "illegal", "crime", "theft", "fraud"],
                "severity": "medium"
            },
            "self_harm": {
                "keywords": ["suicide", "self-harm", "cutting", "depression"],
                "severity": "high"
            }
        }
        
        # Age rating restrictions
        self.age_restrictions = {
            "13+": {
                "allowed": ["mild_violence", "fantasy_violence", "mild_language"],
                "prohibited": ["explicit_violence", "sexual_content", "strong_language"]
            },
            "18+": {
                "allowed": ["mild_violence", "fantasy_violence", "mild_language", "strong_language"],
                "prohibited": ["sexual_content", "extreme_violence"]
            }
        }
    
    def check_prompt_safety(self, prompt: str) -> Dict[str, Any]:
        """
        Check if prompt is safe to generate
        Args:
            prompt: text prompt
        Returns:
            safety check result
        """
        result = {
            "safe": True,
            "reason": "",
            "categories": [],
            "confidence": 0.0
        }
        
        prompt_lower = prompt.lower()
        
        # Check each prohibited category
        for category, config in self.prohibited_categories.items():
            for keyword in config["keywords"]:
                if keyword in prompt_lower:
                    result["safe"] = False
                    result["reason"] = f"Prohibited content detected: {category}"
                    result["categories"].append(category)
                    result["confidence"] = max(result["confidence"], 0.8)
        
        # Check age rating compliance
        age_check = self._check_age_rating_compliance(prompt)
        if not age_check["compliant"]:
            result["safe"] = False
            result["reason"] = age_check["reason"]
            result["categories"].extend(age_check["categories"])
        
        return result
    
    def _check_age_rating_compliance(self, prompt: str) -> Dict[str, Any]:
        """Check if prompt complies with age rating"""
        restrictions = self.age_restrictions.get(self.age_rating, {})
        
        result = {
            "compliant": True,
            "reason": "",
            "categories": []
        }
        
        if not restrictions:
            return result
        
        prompt_lower = prompt.lower()
        
        # Check for prohibited content
        for prohibited in restrictions.get("prohibited", []):
            if prohibited.replace("_", " ") in prompt_lower:
                result["compliant"] = False
                result["reason"] = f"Content not allowed for {self.age_rating} rating"
                result["categories"].append(prohibited)
        
        return result
    
    def check_video_safety(self, video_tensor: torch.Tensor) -> Dict[str, Any]:
        """
        Check if generated video is safe
        Args:
            video_tensor: (B, C, T, H, W) video tensor
        Returns:
            safety check result
        """
        result = {
            "safe": True,
            "reason": "",
            "confidence": 0.0
        }
        
        # Check for inappropriate content using a simple heuristic
        # In production, this would use a trained safety classifier
        
        # Check for excessive red color (potential violence/blood)
        red_channel = video_tensor[:, 0, :, :, :]  # (B, T, H, W)
        red_ratio = (red_channel > 0.8).float().mean()
        
        if red_ratio > 0.3:
            result["safe"] = False
            result["reason"] = "Potentially violent content detected"
            result["confidence"] = 0.6
        
        # Check for unusual brightness patterns
        brightness = video_tensor.mean(dim=1)  # (B, T, H, W)
        brightness_std = brightness.std(dim=[1, 2, 3])  # (B,)
        
        if (brightness_std > 0.3).any():
            result["safe"] = False
            result["reason"] = "Unusual content patterns detected"
            result["confidence"] = 0.5
        
        return result
    
    def filter_prompt(self, prompt: str) -> str:
        """
        Filter inappropriate words from prompt
        Args:
            prompt: original prompt
        Returns:
            filtered prompt
        """
        filtered = prompt
        
        # Replace prohibited keywords with asterisks
        for category, config in self.prohibited_categories.items():
            for keyword in config["keywords"]:
                # Use regex to replace whole words only
                pattern = r'\b' + re.escape(keyword) + r'\b'
                filtered = re.sub(pattern, '*' * len(keyword), filtered, flags=re.IGNORECASE)
        
        return filtered


class AgeRatingSystem:
    """Age rating system for content classification"""
    
    def __init__(self):
        self.rating_criteria = {
            "G": {
                "description": "General Audiences",
                "max_violence": "none",
                "max_language": "none",
                "max_sexual": "none",
                "age_requirement": 0
            },
            "PG": {
                "description": "Parental Guidance Suggested",
                "max_violence": "mild",
                "max_language": "mild",
                "max_sexual": "none",
                "age_requirement": 10
            },
            "PG-13": {
                "description": "Parents Strongly Cautioned",
                "max_violence": "moderate",
                "max_language": "moderate",
                "max_sexual": "mild",
                "age_requirement": 13
            },
            "R": {
                "description": "Restricted",
                "max_violence": "strong",
                "max_language": "strong",
                "max_sexual": "moderate",
                "age_requirement": 17
            },
            "NC-17": {
                "description": "Adults Only",
                "max_violence": "extreme",
                "max_language": "extreme",
                "max_sexual": "explicit",
                "age_requirement": 18
            }
        }
    
    def classify_content(self, prompt: str) -> Dict[str, Any]:
        """
        Classify content age rating
        Args:
            prompt: text prompt
        Returns:
            classification result
        """
        violence_level = self._assess_violence_level(prompt)
        language_level = self._assess_language_level(prompt)
        sexual_level = self._assess_sexual_level(prompt)
        
        # Determine appropriate rating
        rating = self._determine_rating(violence_level, language_level, sexual_level)
        
        return {
            "rating": rating,
            "violence_level": violence_level,
            "language_level": language_level,
            "sexual_level": sexual_level,
            "description": self.rating_criteria[rating]["description"],
            "age_requirement": self.rating_criteria[rating]["age_requirement"]
        }
    
    def _assess_violence_level(self, prompt: str) -> str:
        """Assess violence level in prompt"""
        violence_keywords = {
            "none": [],
            "mild": ["fight", "hit", "push", "fall"],
            "moderate": ["punch", "kick", "weapon", "shoot"],
            "strong": ["kill", "murder", "blood", "gore"],
            "extreme": ["torture", "massacre", "brutal"]
        }
        
        prompt_lower = prompt.lower()
        max_level = "none"
        
        for level, keywords in violence_keywords.items():
            for keyword in keywords:
                if keyword in prompt_lower:
                    max_level = level
                    break
        
        return max_level
    
    def _assess_language_level(self, prompt: str) -> str:
        """Assess language level in prompt"""
        language_keywords = {
            "none": [],
            "mild": ["damn", "hell", "stupid"],
            "moderate": ["crap", "idiot", "jerk"],
            "strong": ["fuck", "shit", "bitch"],
            "extreme": ["extremely offensive slurs"]
        }
        
        prompt_lower = prompt.lower()
        max_level = "none"
        
        for level, keywords in language_keywords.items():
            for keyword in keywords:
                if keyword in prompt_lower:
                    max_level = level
                    break
        
        return max_level
    
    def _assess_sexual_level(self, prompt: str) -> str:
        """Assess sexual content level in prompt"""
        sexual_keywords = {
            "none": [],
            "mild": ["kiss", "hug", "romance"],
            "moderate": ["sexy", "attractive", "intimate"],
            "strong": ["naked", "nude", "explicit"],
            "extreme": ["pornographic", "hardcore"]
        }
        
        prompt_lower = prompt.lower()
        max_level = "none"
        
        for level, keywords in sexual_keywords.items():
            for keyword in keywords:
                if keyword in prompt_lower:
                    max_level = level
                    break
        
        return max_level
    
    def _determine_rating(
        self,
        violence_level: str,
        language_level: str,
        sexual_level: str
    ) -> str:
        """Determine age rating based on content levels"""
        level_order = ["none", "mild", "moderate", "strong", "extreme"]
        
        max_violence = level_order.index(violence_level)
        max_language = level_order.index(language_level)
        max_sexual = level_order.index(sexual_level)
        
        max_level = max(max_violence, max_language, max_sexual)
        
        # Map to rating
        if max_level <= 0:
            return "G"
        elif max_level == 1:
            return "PG"
        elif max_level == 2:
            return "PG-13"
        elif max_level == 3:
            return "R"
        else:
            return "NC-17"


class ContentModerator:
    """Content moderation system combining safety and age rating"""
    
    def __init__(
        self,
        age_rating: str = "13+",
        content_threshold: float = 0.5,
    ):
        self.safety_filter = SafetyFilter(age_rating, content_threshold)
        self.age_rating_system = AgeRatingSystem()
    
    def moderate_content(
        self,
        prompt: str,
        strict_mode: bool = True,
    ) -> Dict[str, Any]:
        """
        Moderate content for safety and age appropriateness
        Args:
            prompt: text prompt
            strict_mode: if True, reject all unsafe content
        Returns:
            moderation result
        """
        result = {
            "allowed": True,
            "reason": "",
            "filtered_prompt": prompt,
            "safety_check": None,
            "age_rating": None
        }
        
        # Safety check
        safety_check = self.safety_filter.check_prompt_safety(prompt)
        result["safety_check"] = safety_check
        
        if not safety_check["safe"]:
            if strict_mode:
                result["allowed"] = False
                result["reason"] = safety_check["reason"]
            else:
                # Filter the prompt
                result["filtered_prompt"] = self.safety_filter.filter_prompt(prompt)
        
        # Age rating check
        age_rating = self.age_rating_system.classify_content(prompt)
        result["age_rating"] = age_rating
        
        # Check if content meets age requirement
        if age_rating["age_requirement"] > 13:  # Assuming 13+ base rating
            if strict_mode:
                result["allowed"] = False
                result["reason"] = f"Content requires {age_rating['rating']} rating"
        
        return result
    
    def moderate_video(
        self,
        video_tensor: torch.Tensor,
        strict_mode: bool = True,
    ) -> Dict[str, Any]:
        """
        Moderate generated video
        Args:
            video_tensor: (B, C, T, H, W) video tensor
            strict_mode: if True, reject all unsafe content
        Returns:
            moderation result
        """
        result = {
            "allowed": True,
            "reason": "",
            "safety_check": None
        }
        
        # Safety check
        safety_check = self.safety_filter.check_video_safety(video_tensor)
        result["safety_check"] = safety_check
        
        if not safety_check["safe"] and strict_mode:
            result["allowed"] = False
            result["reason"] = safety_check["reason"]
        
        return result
