def validate_input(form_data):
    """
    Validates form data to ensure they are numeric values and within realistic agricultural ranges.
    Returns:
        (is_valid, error_msg, list_of_floats)
    """
    errors = []
    validated_values = []
    
    fields = [
        ("N", "Nitrogen", 0, 150),
        ("P", "Phosphorus", 5, 150),
        ("K", "Potassium", 5, 250),
        ("temperature", "Temperature", 0, 50),
        ("humidity", "Humidity", 0, 100),
        ("ph", "pH", 0, 14),
        ("rainfall", "Rainfall", 0, 400)
    ]
    
    for key, label, min_val, max_val in fields:
        val_str = form_data.get(key, "").strip()
        if not val_str:
            errors.append(f"{label} is required.")
            continue
        try:
            val_float = float(val_str)
            if val_float < min_val or val_float > max_val:
                errors.append(f"{label} must be between {min_val} and {max_val}.")
            else:
                validated_values.append(val_float)
        except ValueError:
            errors.append(f"{label} must be a valid numeric value.")
            
    if errors:
        return False, " | ".join(errors), []
    return True, "", validated_values

def get_crop_description(crop_name):
    """
    Returns a brief, student-friendly explanation of the crop's requirements.
    """
    crop_name = crop_name.lower().strip()
    
    descriptions = {
        "rice": "Rice is a staple crop that requires heavy rainfall, high humidity, warm temperatures (above 25°C), and slightly acidic soil (pH 5.5 - 6.5) to retain water efficiently.",
        "maize": "Maize (corn) grows well in rich, well-drained soils with moderate rainfall and warm weather. It requires good sunshine and moderate nitrogen levels.",
        "chickpea": "Chickpea is a cool-season legume. It thrives in clayey-loam soil with minimal rainfall, dry weather conditions, and moderate temperatures.",
        "kidneybeans": "Kidney beans require well-aerated soils and moderate temperatures. They are highly sensitive to frost and waterlogging conditions.",
        "pigeonpeas": "Pigeonpeas are drought-resistant crops. They grow in warm climates and prefer sandy-loam soils with moderate organic matter.",
        "mothbeans": "Moth beans are highly drought-resistant and are primarily grown in arid and semi-arid regions with sandy soils and low rainfall.",
        "mungbean": "Mung beans grow quickly and thrive in warm temperatures with light, sandy-loam soils. They require very little water compared to other crops.",
        "blackgram": "Blackgram is a warm-weather crop requiring clayey soil, moderate temperature, and medium rainfall. It helps restore soil nitrogen levels.",
        "lentil": "Lentils grow well in cool temperatures and well-drained loam soils. They do not tolerate water stagnation and need low to moderate rainfall.",
        "pomegranate": "Pomegranate thrives in semi-arid conditions and is highly tolerant to heat and drought. It grows well in sandy-loam to clay soils.",
        "banana": "Banana requires a warm, tropical climate, high humidity, rich loamy soil, and constant supply of moisture (heavy irrigation or rainfall).",
        "mango": "Mango is a tropical fruit tree. It prefers warm climates, deep well-drained soil, and is sensitive to frost and heavy water stagnation.",
        "grapes": "Grapes grow best in warm, dry climates with deep, gravelly, well-drained soils. They require moderate temperatures and low humidity.",
        "watermelon": "Watermelon requires warm climates, sandy soils, long periods of hot sunlight, and moderate water levels during early growth.",
        "muskmelon": "Muskmelon thrives in warm, dry weather and sandy-loam soils. It requires plenty of sunshine and is sensitive to frost.",
        "apple": "Apple is a temperate crop. It requires cool temperatures (chill hours), rich loamy soil, and moderate rainfall during the growing season.",
        "orange": "Orange trees require well-drained soils, warm temperatures with plenty of sunshine, and moderate to high rainfall/irrigation.",
        "papaya": "Papaya grows in warm, humid, tropical climates. It requires well-drained, fertile soil and is highly sensitive to frost and waterlogging.",
        "coconut": "Coconut palms grow well in tropical coastal areas with sandy-loam soil, warm temperatures, and high humidity.",
        "cotton": "Cotton requires warm temperatures, moderate rainfall during growth, dry weather during harvest, and fertile, well-drained black soil.",
        "jute": "Jute is a commercial fiber crop that requires hot, humid climates, sandy-loam alluvial soil, and heavy rainfall.",
        "coffee": "Coffee grows well in warm, humid, highland tropical climates with well-drained, organic-rich soil and moderate rainfall."
    }
    
    default_desc = f"{crop_name.capitalize()} is predicted as the most suitable crop based on the optimal matching of soil nutrients and weather conditions."
    return descriptions.get(crop_name, default_desc)
