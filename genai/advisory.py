from typing import Any

from deep_learning.class_mapping import CLASS_NAMES


HEALTHY_ADVICE = {
    "overview": "The model identified the crop class as healthy. This is a model-based screening result, not a laboratory diagnosis.",
    "symptoms": ["No disease-specific symptoms are indicated by the submitted result."],
    "causes": ["No disease was predicted; ongoing stress can still be caused by pests, nutrient imbalance, or weather."],
    "environment": ["Monitor temperature, moisture, and airflow as part of routine crop care."],
    "prevention": ["Maintain balanced nutrition, appropriate irrigation, sanitation, and good field airflow."],
    "management": ["Inspect plants regularly, remove severely damaged tissue, rotate crops where suitable, and keep clean records."],
    "monitoring": ["Check a representative sample of plants weekly.", "Compare new symptoms with healthy reference plants.", "Document irrigation and weather conditions."],
    "expert_help": "Seek an agricultural expert if new lesions, widespread wilting, pest activity, or unexplained decline appears.",
}


def _disease_advice(name: str) -> dict[str, list[str] | str]:
    crop, disease = name.split("___", 1) if "___" in name else ("Crop", name)
    disease_label = disease.replace("_", " ")
    crop_label = crop.replace("_", " ").replace("(maize)", "maize")
    return {
        "overview": f"The model suggested {disease_label} for {crop_label}. This screening result should be confirmed by field inspection or a qualified agricultural professional.",
        "symptoms": [
            f"Look for changes characteristic of {disease_label}, especially on leaves.",
            "Compare multiple affected plants rather than using one isolated spot.",
        ],
        "causes": [
            "Likely causes can include the specific plant pathogen and local environmental stress.",
            "Spore spread, contaminated tools, irrigation splash, or infected residues may contribute.",
        ],
        "environment": [
            "Leaf wetness, humidity, temperature, crowding, and poor airflow can affect disease development.",
            "Recent weather and irrigation should be documented for diagnosis.",
        ],
        "prevention": [
            "Use healthy planting material and locally recommended resistant varieties when available.",
            "Improve spacing and airflow, avoid unnecessary overhead irrigation, and sanitize tools.",
            "Remove heavily infected plant material safely and follow local agricultural guidance.",
        ],
        "management": [
            "Isolate the first affected plants when practical and inspect neighboring plants.",
            "Use integrated pest management and maintain balanced irrigation and nutrition.",
            "Do not apply a pesticide or chemical based only on this screen.",
        ],
        "monitoring": [
            "Inspect affected plants every 2–3 days.",
            "Record symptom changes, weather, irrigation, and any intervention.",
            "Photograph similar leaves to track progression.",
        ],
        "expert_help": "Consult a qualified local agricultural extension officer or plant pathologist before disease-specific chemical treatment.",
    }


def generate_advisory(prediction: dict[str, Any]) -> dict[str, Any]:
    predicted_class = prediction.get("predicted_class")
    if predicted_class not in CLASS_NAMES:
        raise ValueError("Unsupported prediction class.")

    healthy = bool(prediction.get("healthy"))
    information = HEALTHY_ADVICE.copy() if healthy else _disease_advice(predicted_class)
    return {
        "prediction_id": prediction.get("prediction_id"),
        "crop": prediction.get("crop", ""),
        "disease": prediction.get("disease", ""),
        "predicted_class": predicted_class,
        "confidence": prediction.get("confidence"),
        "model": prediction.get("model", ""),
        "healthy": healthy,
        "provider": "knowledge-based",
        "disclaimer": "This advisory is model-based screening information, not a confirmed laboratory diagnosis.",
        **information,
    }
