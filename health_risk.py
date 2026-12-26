def get_cpcb_category(aqi: float) -> dict:
    aqi = max(0.0, float(aqi))
    if aqi <= 50:
        return {"category": "Good", "color": "#2ecc71", "bg": "#eafaf1", "score": 1}
    elif aqi <= 100:
        return {"category": "Satisfactory", "color": "#9acd32", "bg": "#f4fae6", "score": 2}
    elif aqi <= 200:
        return {"category": "Moderate", "color": "#f1c40f", "bg": "#fef9e7", "score": 3}
    elif aqi <= 300:
        return {"category": "Poor", "color": "#e67e22", "bg": "#fdf2e9", "score": 4}
    elif aqi <= 400:
        return {"category": "Very Poor", "color": "#e74c3c", "bg": "#fdedec", "score": 5}
    else:
        return {"category": "Severe", "color": "#8e0000", "bg": "#f9ebea", "score": 6}


def get_health_risks(aqi: float) -> dict:
    """Return CPCB category and tailored advice for 3 population groups."""
    aqi = max(0.0, float(aqi))
    info = get_cpcb_category(aqi)

    if aqi <= 50:
        general = ("Low Risk", "Minimal impact. Safe for all outdoor activities.")
        children = ("Low Risk", "Safe for outdoor play and school sports.")
        elderly = ("Low Risk", "Minimal impact. Normal daily activities are fine.")
    elif aqi <= 100:
        general = ("Low–Moderate", "Air quality is acceptable for most people.")
        children = ("Caution", "Minor breathing discomfort possible for very sensitive kids.")
        elderly = ("Caution", "Sensitive people with asthma/heart issues should monitor symptoms.")
    elif aqi <= 200:
        general = ("Moderate Risk", "Possible breathing discomfort for people with lung/heart disease.")
        children = ("High Caution", "Limit prolonged heavy outdoor play during peak traffic hours.")
        elderly = ("High Risk", "Avoid heavy exertion outdoors; keep rescue inhalers handy.")
    elif aqi <= 300:
        general = ("Poor — Caution", "Breathing discomfort to most people on prolonged exposure.")
        children = ("Avoid Outdoor", "Move sports indoors. Keep windows closed during peak hours.")
        elderly = ("Very High Risk", "Stay indoors as much as possible. Wear an N95 mask if stepping out.")
    elif aqi <= 400:
        general = ("Very Poor — High", "Respiratory illness likely on prolonged exposure. Wear an N95 mask outside.")
        children = ("Stay Indoors", "Cancel outdoor activities. Use an air purifier if available.")
        elderly = ("Severe Risk", "Strictly remain indoors. Watch for coughing, wheezing, or chest pain.")
    else:
        general = ("Severe — Alert", "Serious health impact even on healthy people. Avoid going outside.")
        children = ("Emergency Risk", "Keep indoors with sealed windows and air filtration.")
        elderly = ("Critical Risk", "Zero outdoor exposure. Seek medical help immediately if breathless.")

    return {
        "aqi": round(aqi, 1),
        "category": info["category"],
        "color": info["color"],
        "bg": info["bg"],
        "score": info["score"],
        "groups": {
            "General Public": {"level": general[0], "advice": general[1], "color": info["color"]},
            "Children": {"level": children[0], "advice": children[1], "color": "#e67e22" if aqi > 100 and aqi <= 200 else info["color"]},
            "Elderly & Asthma": {"level": elderly[0], "advice": elderly[1], "color": "#e74c3c" if aqi > 150 and aqi <= 300 else info["color"]},
        },
    }