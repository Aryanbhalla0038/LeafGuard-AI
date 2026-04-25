"""
LeafGuard AI — Treatment Recommendation Engine
Maps diseases to evidence-based treatment plans.
"""

from typing import Dict, List, Optional

# ── Treatment Database ───────────────────────────────────────────
TREATMENT_DATABASE = {
    "Apple Scab": {
        "description": "Fungal disease caused by Venturia inaequalis. Appears as olive-green to brown spots on leaves and fruit.",
        "severity_levels": {
            "low": "Minor spotting on a few leaves. Monitor and apply preventive measures.",
            "moderate": "Spreading to multiple leaves/branches. Immediate treatment recommended.",
            "severe": "Widespread infection. Aggressive treatment and removal of affected parts needed."
        },
        "organic_remedies": [
            "Apply neem oil spray (2 tablespoons per gallon of water) every 7-14 days",
            "Use sulfur-based fungicide during spring",
            "Apply compost tea as foliar spray to boost plant immunity",
            "Remove and destroy fallen infected leaves to reduce inoculum"
        ],
        "chemical_treatments": [
            "Myclobutanil (Rally) — systemic fungicide, apply at green tip stage",
            "Captan 50 WP — contact fungicide, apply during bloom",
            "Mancozeb — protective fungicide, apply preventively"
        ],
        "prevention_tips": [
            "Choose scab-resistant apple varieties (Liberty, Enterprise, GoldRush)",
            "Ensure adequate spacing between trees for air circulation",
            "Prune to open canopy and reduce humidity",
            "Apply urea spray to fallen leaves in autumn to speed decomposition"
        ],
        "urgency": "moderate",
        "spread_risk": "high"
    },
    "Black Rot": {
        "description": "Caused by Botryosphaeria obtusa. Affects leaves, fruit, and bark of apple trees.",
        "severity_levels": {
            "low": "Small 'frog-eye' leaf spots. Early intervention is effective.",
            "moderate": "Expanding leaf spots and some fruit rot. Treat promptly.",
            "severe": "Extensive cankers on branches, widespread fruit loss."
        },
        "organic_remedies": [
            "Copper-based fungicide spray (Bordeaux mixture) at dormant stage",
            "Neem oil applications during growing season",
            "Remove mummified fruits and prune out cankers",
            "Apply potassium bicarbonate solution"
        ],
        "chemical_treatments": [
            "Thiophanate-methyl (Topsin M) — apply at petal fall",
            "Captan — apply at 10-14 day intervals",
            "Myclobutanil — systemic protection"
        ],
        "prevention_tips": [
            "Remove all dead wood and mummified fruits annually",
            "Maintain tree vigor through proper fertilization",
            "Avoid wounding trees during wet conditions",
            "Apply dormant copper spray before bud break"
        ],
        "urgency": "high",
        "spread_risk": "moderate"
    },
    "Cedar Apple Rust": {
        "description": "Fungal disease requiring two hosts: cedar/juniper and apple. Caused by Gymnosporangium juniperi-virginianae.",
        "severity_levels": {
            "low": "Few yellow-orange spots on upper leaf surface.",
            "moderate": "Multiple spots with tube-like structures on leaf undersides.",
            "severe": "Heavy defoliation, significant fruit infection."
        },
        "organic_remedies": [
            "Remove nearby juniper/cedar trees within 2 miles if possible",
            "Apply sulfur-based fungicide preventively",
            "Use neem oil during active infection period",
            "Bolster plant immunity with compost applications"
        ],
        "chemical_treatments": [
            "Myclobutanil — apply from pink bud through 2nd cover spray",
            "Triadimefon — effective systemic fungicide",
            "Fenarimol — apply at pink bud stage"
        ],
        "prevention_tips": [
            "Plant rust-resistant apple varieties (Redfree, Liberty, Freedom)",
            "Remove galls from cedar trees before they produce spores (March-April)",
            "Maintain good air circulation in orchards"
        ],
        "urgency": "moderate",
        "spread_risk": "moderate"
    },
    "Powdery Mildew": {
        "description": "Common fungal disease appearing as white powdery coating on leaves. Thrives in warm, humid conditions.",
        "severity_levels": {
            "low": "Small patches of white powder on few leaves.",
            "moderate": "Spreading across multiple leaves, possible leaf curling.",
            "severe": "Plant extensively covered, stunted growth, leaf drop."
        },
        "organic_remedies": [
            "Milk spray solution (40% milk, 60% water) applied weekly",
            "Potassium bicarbonate spray (1 tablespoon per gallon)",
            "Neem oil application every 7-14 days",
            "Garlic extract spray as natural fungicide"
        ],
        "chemical_treatments": [
            "Sulfur dust or wettable sulfur — apply when conditions favor disease",
            "Trifloxystrobin (Flint) — broad-spectrum strobilurin",
            "Myclobutanil — systemic protection"
        ],
        "prevention_tips": [
            "Improve air circulation through pruning and spacing",
            "Avoid overhead watering; water at base of plants",
            "Remove and destroy infected plant debris",
            "Ensure adequate sunlight (6+ hours daily)"
        ],
        "urgency": "moderate",
        "spread_risk": "high"
    },
    "Cercospora Leaf Spot": {
        "description": "Caused by Cercospora zeae-maydis. Appears as rectangular gray lesions on corn leaves.",
        "severity_levels": {
            "low": "Few small lesions on lower leaves.",
            "moderate": "Lesions spreading to mid-canopy, potential yield impact.",
            "severe": "Widespread blighting, significant photosynthetic loss."
        },
        "organic_remedies": [
            "Crop rotation with non-host crops (soybeans, small grains)",
            "Tillage to bury infected residue",
            "Maintain balanced soil nutrition, especially potassium"
        ],
        "chemical_treatments": [
            "Pyraclostrobin (Headline) — apply at VT-R1 growth stage",
            "Azoxystrobin + Propiconazole (Quilt) — broad spectrum",
            "Trifloxystrobin + Prothioconazole — premium protection"
        ],
        "prevention_tips": [
            "Plant gray leaf spot resistant hybrids",
            "Rotate crops — avoid corn-on-corn",
            "Manage residue through tillage or decomposition",
            "Scout fields regularly from V8 onwards"
        ],
        "urgency": "moderate",
        "spread_risk": "high"
    },
    "Common Rust": {
        "description": "Caused by Puccinia sorghi. Produces cinnamon-brown pustules on both leaf surfaces of corn.",
        "severity_levels": {
            "low": "Scattered pustules on lower leaves.",
            "moderate": "Pustules on mid to upper leaves, increasing density.",
            "severe": "Dense pustules causing premature senescence."
        },
        "organic_remedies": [
            "Plant resistant hybrids — most effective strategy",
            "Early planting to avoid peak spore dispersal",
            "Remove volunteer corn plants that harbor the pathogen"
        ],
        "chemical_treatments": [
            "Propiconazole (Tilt) — apply when pustules first appear",
            "Azoxystrobin (Quadris) — preventive strobilurin",
            "Mancozeb — contact protectant"
        ],
        "prevention_tips": [
            "Use rust-resistant corn hybrids",
            "Scout fields weekly during tassel to silk stages",
            "Fungicide application is economical only in sweet corn or seed corn"
        ],
        "urgency": "low",
        "spread_risk": "moderate"
    },
    "Northern Leaf Blight": {
        "description": "Caused by Exserohilum turcicum. Produces long, elliptical gray-green lesions on corn leaves.",
        "severity_levels": {
            "low": "Few cigar-shaped lesions on lower leaves.",
            "moderate": "Lesions reaching ear leaf, up to 4 inches long.",
            "severe": "Leaves blighting from bottom up, severe yield loss."
        },
        "organic_remedies": [
            "Crop rotation — 1-2 year break from corn",
            "Tillage to break down infected residue",
            "Balanced fertility program"
        ],
        "chemical_treatments": [
            "Azoxystrobin + Propiconazole combination",
            "Picoxystrobin (Aproach) — newer chemistry",
            "Application timing: VT (tasseling) for best ROI"
        ],
        "prevention_tips": [
            "Select hybrids with Ht resistance genes",
            "Avoid continuous corn in fields with history",
            "Monitor weather — disease favored by cool, wet conditions"
        ],
        "urgency": "moderate",
        "spread_risk": "high"
    },
    "Esca (Black Measles)": {
        "description": "Complex fungal disease of grapes. Causes 'tiger stripe' patterns on leaves and berry speckling.",
        "severity_levels": {
            "low": "Mild interveinal discoloration on few leaves.",
            "moderate": "Tiger-striping on multiple vines, some berry damage.",
            "severe": "Apoplexy — sudden wilting and death of vines."
        },
        "organic_remedies": [
            "Prune out infected wood during dormant season",
            "Apply Trichoderma biocontrol agents to pruning wounds",
            "Maintain vine vigor through balanced nutrition"
        ],
        "chemical_treatments": [
            "No fully effective chemical control exists",
            "Sodium arsenite (banned in most countries)",
            "Fosetyl-Al trunk injection — experimental"
        ],
        "prevention_tips": [
            "Protect pruning wounds with wound sealant",
            "Avoid large pruning cuts — use double pruning",
            "Remove severely affected vines to reduce spread",
            "Delay pruning to late dormancy when wounds heal faster"
        ],
        "urgency": "high",
        "spread_risk": "low"
    },
    "Leaf Blight": {
        "description": "Bacterial or fungal leaf blight causing rapid browning and death of leaf tissue.",
        "severity_levels": {
            "low": "Small brown patches on leaf margins.",
            "moderate": "Expanding necrotic areas, partial defoliation.",
            "severe": "Complete leaf death, branch dieback."
        },
        "organic_remedies": [
            "Remove and destroy infected leaves immediately",
            "Apply copper hydroxide spray",
            "Improve drainage and air circulation",
            "Mulch to prevent soil splash"
        ],
        "chemical_treatments": [
            "Copper-based bactericides/fungicides",
            "Mancozeb for fungal leaf blight",
            "Streptomycin (where permitted) for bacterial blight"
        ],
        "prevention_tips": [
            "Avoid overhead irrigation",
            "Space plants adequately for airflow",
            "Sanitize pruning tools between cuts",
            "Remove plant debris at end of season"
        ],
        "urgency": "moderate",
        "spread_risk": "high"
    },
    "Huanglongbing": {
        "description": "Also called Citrus Greening. Devastating bacterial disease spread by Asian citrus psyllid. No cure exists.",
        "severity_levels": {
            "low": "Asymmetric blotchy mottling on leaves.",
            "moderate": "Yellow shoots, small lopsided fruit, declining yields.",
            "severe": "Tree decline, unmarketable fruit, eventual death."
        },
        "organic_remedies": [
            "Enhanced nutrition program (foliar micronutrients)",
            "Thermotherapy — heat treatment of infected trees (experimental)",
            "Reflective mulch to deter psyllid vectors"
        ],
        "chemical_treatments": [
            "No cure — manage psyllid vector with imidacloprid",
            "Oxytetracycline trunk injection (research permit only)",
            "Cyfluthrin or fenpropathrin for psyllid control"
        ],
        "prevention_tips": [
            "Use certified disease-free nursery stock only",
            "Control Asian citrus psyllid populations aggressively",
            "Remove infected trees to reduce inoculum",
            "Report suspected cases to agricultural authorities"
        ],
        "urgency": "critical",
        "spread_risk": "critical"
    },
    "Bacterial Spot": {
        "description": "Caused by Xanthomonas species. Creates small, water-soaked spots that turn brown on leaves and fruit.",
        "severity_levels": {
            "low": "Few scattered spots on lower leaves.",
            "moderate": "Spots merging, leaf yellowing and drop.",
            "severe": "Widespread defoliation, fruit lesions, significant yield loss."
        },
        "organic_remedies": [
            "Copper hydroxide spray at 7-10 day intervals",
            "Biological control: Bacillus subtilis (Serenade)",
            "Acibenzolar-S-methyl for systemic acquired resistance"
        ],
        "chemical_treatments": [
            "Fixed copper + mancozeb tank mix",
            "Streptomycin (limited efficacy, resistance common)",
            "Copper hydroxide (Kocide 3000)"
        ],
        "prevention_tips": [
            "Use pathogen-free seed and transplants",
            "Avoid overhead irrigation — use drip",
            "Rotate with non-solanaceous crops for 2+ years",
            "Stake plants and prune for air circulation"
        ],
        "urgency": "high",
        "spread_risk": "high"
    },
    "Early Blight": {
        "description": "Caused by Alternaria solani. Creates concentric ring ('target spot') lesions on lower leaves first.",
        "severity_levels": {
            "low": "Small target-like spots on older lower leaves.",
            "moderate": "Spreading upward, leaf yellowing and defoliation.",
            "severe": "Stem cankers, tuber infection, major yield loss."
        },
        "organic_remedies": [
            "Copper fungicide spray every 7-10 days",
            "Bacillus subtilis biological fungicide",
            "Remove lower infected leaves promptly",
            "Mulch heavily to prevent soil splash"
        ],
        "chemical_treatments": [
            "Chlorothalonil (Bravo) — contact protectant",
            "Azoxystrobin (Amistar) — systemic strobilurin",
            "Difenoconazole + Cyprodinil — premium systemic combo"
        ],
        "prevention_tips": [
            "Rotate crops — 3 year break from solanaceous crops",
            "Ensure adequate plant nutrition (nitrogen, potassium)",
            "Stake tomato plants for better air circulation",
            "Water early in day; avoid wetting foliage"
        ],
        "urgency": "moderate",
        "spread_risk": "moderate"
    },
    "Late Blight": {
        "description": "Caused by Phytophthora infestans. The disease that caused the Irish Potato Famine. Rapidly devastating.",
        "severity_levels": {
            "low": "Water-soaked spots on leaf edges, white mold on undersides.",
            "moderate": "Rapidly expanding brown/black lesions, stem infection.",
            "severe": "Complete plant collapse within days, tuber rot."
        },
        "organic_remedies": [
            "Copper-based fungicide spray immediately upon detection",
            "Remove and destroy ALL infected plant material",
            "Hill potatoes deeply to protect tubers",
            "Promote air flow — wide spacing, proper pruning"
        ],
        "chemical_treatments": [
            "Chlorothalonil — preventive only, reapply every 5-7 days",
            "Metalaxyl/Mefenoxam (Ridomil) — systemic, resistance risk",
            "Cymoxanil + Mancozeb — curative + protectant combo"
        ],
        "prevention_tips": [
            "Plant certified disease-free seed potatoes",
            "Destroy volunteer potatoes and cull piles",
            "Monitor weather — cool, wet conditions trigger outbreaks",
            "React immediately — this disease spreads in hours"
        ],
        "urgency": "critical",
        "spread_risk": "critical"
    },
    "Leaf Mold": {
        "description": "Caused by Passalora fulva. Yellow patches on upper leaves with olive-green mold on undersides. Greenhouse disease.",
        "severity_levels": {
            "low": "Yellow spots on few leaves, minor mold underneath.",
            "moderate": "Spreading across canopy, increasing defoliation.",
            "severe": "Extensive leaf drop, fruit quality impact."
        },
        "organic_remedies": [
            "Improve ventilation — open vents, use fans in greenhouses",
            "Reduce humidity below 85%",
            "Apply Bacillus amyloliquefaciens biological fungicide",
            "Remove infected leaves immediately"
        ],
        "chemical_treatments": [
            "Chlorothalonil — preventive contact fungicide",
            "Azoxystrobin — systemic strobilurin",
            "Myclobutanil — systemic triazole"
        ],
        "prevention_tips": [
            "Grow resistant tomato varieties (with Cf genes)",
            "Maintain greenhouse humidity below 85%",
            "Avoid overhead watering completely",
            "Space plants widely for optimal airflow"
        ],
        "urgency": "moderate",
        "spread_risk": "moderate"
    },
    "Septoria Leaf Spot": {
        "description": "Caused by Septoria lycopersici. Small circular spots with dark borders and gray centers on tomato foliage.",
        "severity_levels": {
            "low": "Spots on lowest leaves only.",
            "moderate": "Spreading upward, lower leaves yellowing and dropping.",
            "severe": "Severe defoliation exposing fruit to sunscald."
        },
        "organic_remedies": [
            "Copper fungicide spray at first sign of disease",
            "Potassium bicarbonate spray",
            "Remove bottom 12 inches of leaves preventively",
            "Mulch to prevent rain splash from soil"
        ],
        "chemical_treatments": [
            "Chlorothalonil (Daconil) — gold standard protectant",
            "Mancozeb — effective and economical",
            "Azoxystrobin — systemic option"
        ],
        "prevention_tips": [
            "3-year crop rotation away from tomatoes",
            "Remove all tomato debris at season end",
            "Stake and prune for maximum air circulation",
            "Apply mulch to prevent soil-borne spore splash"
        ],
        "urgency": "moderate",
        "spread_risk": "high"
    },
    "Spider Mites": {
        "description": "Two-spotted spider mites (Tetranychus urticae). Tiny pests causing stippling, bronzing, and fine webbing.",
        "severity_levels": {
            "low": "Fine stippling on lower leaves, some yellowing.",
            "moderate": "Visible webbing, leaf bronzing, mite colonies evident.",
            "severe": "Heavy webbing, defoliation, plant stress, yield loss."
        },
        "organic_remedies": [
            "Strong water spray to knock off mites (repeat every 3 days)",
            "Insecticidal soap spray — thorough coverage needed",
            "Neem oil spray — disrupts mite reproduction",
            "Release predatory mites (Phytoseiulus persimilis)"
        ],
        "chemical_treatments": [
            "Abamectin (Agri-Mek) — most effective miticide",
            "Bifenazate (Acramite) — selective, long residual",
            "Spiromesifen (Oberon) — lipid synthesis inhibitor"
        ],
        "prevention_tips": [
            "Monitor regularly — use hand lens on leaf undersides",
            "Maintain humidity — mites thrive in dry, hot conditions",
            "Avoid broad-spectrum insecticides that kill mite predators",
            "Dust-free environment — wash foliage regularly"
        ],
        "urgency": "moderate",
        "spread_risk": "high"
    },
    "Target Spot": {
        "description": "Caused by Corynespora cassiicola. Brown circular spots with concentric rings on tomato leaves.",
        "severity_levels": {
            "low": "Small spots on lower canopy.",
            "moderate": "Larger lesions, defoliation beginning.",
            "severe": "Extensive defoliation, fruit lesions possible."
        },
        "organic_remedies": [
            "Copper hydroxide applications",
            "Improve air circulation through pruning",
            "Apply biological fungicides (Bacillus species)"
        ],
        "chemical_treatments": [
            "Chlorothalonil — preventive protection",
            "Fluoxastrobin (Evito) — systemic strobilurin",
            "Boscalid + Pyraclostrobin (Pristine)"
        ],
        "prevention_tips": [
            "Rotate crops away from solanaceous hosts",
            "Manage lower canopy through leaf removal",
            "Drip irrigation instead of overhead watering"
        ],
        "urgency": "moderate",
        "spread_risk": "moderate"
    },
    "Yellow Leaf Curl Virus": {
        "description": "Tomato Yellow Leaf Curl Virus (TYLCV). Spread by whiteflies. Causes severe stunting and yield loss.",
        "severity_levels": {
            "low": "Mild upward leaf curling on new growth.",
            "moderate": "Stunted growth, yellowing margins, flower drop.",
            "severe": "Severe stunting, no fruit set, plant may die."
        },
        "organic_remedies": [
            "Yellow sticky traps to monitor and reduce whiteflies",
            "Reflective mulch to repel whiteflies",
            "Neem oil spray to reduce whitefly populations",
            "Row covers during early establishment"
        ],
        "chemical_treatments": [
            "Imidacloprid soil drench for whitefly control",
            "Cyantraniliprole (Cyazypyr) — newer whitefly chemistry",
            "No cure for virus — manage the vector"
        ],
        "prevention_tips": [
            "Plant TYLCV-resistant varieties (Ty-1, Ty-3 genes)",
            "Use virus-free transplants from reputable nurseries",
            "Remove infected plants immediately — do not compost",
            "Control weeds that harbor whiteflies"
        ],
        "urgency": "critical",
        "spread_risk": "critical"
    },
    "Mosaic Virus": {
        "description": "Tomato Mosaic Virus (ToMV). Extremely stable virus spread by contact. Causes mosaic patterns and deformation.",
        "severity_levels": {
            "low": "Light/dark green mosaic on young leaves.",
            "moderate": "Leaf curling, mosaic + fern-leaf symptoms.",
            "severe": "Severe stunting, internal fruit browning, total crop loss."
        },
        "organic_remedies": [
            "Remove infected plants immediately and destroy",
            "Wash hands with milk solution before handling plants",
            "No cure — prevention and sanitation are key"
        ],
        "chemical_treatments": [
            "No chemical treatment exists for viral diseases",
            "Cross-protection with mild virus strains (research only)"
        ],
        "prevention_tips": [
            "Plant TMV/ToMV resistant varieties (Tm-2 gene)",
            "Sanitize all tools with 10% bleach or milk",
            "Do not use tobacco products near tomatoes",
            "Wash hands thoroughly between handling plants"
        ],
        "urgency": "high",
        "spread_risk": "critical"
    },
    "Leaf Scorch": {
        "description": "Fungal leaf scorch causing irregular purple or brown patches that spread across strawberry leaves.",
        "severity_levels": {
            "low": "Small purple spots on older leaves.",
            "moderate": "Spots enlarging and merging on multiple leaves.",
            "severe": "Widespread scorching, plant vigor severely reduced."
        },
        "organic_remedies": [
            "Remove and destroy infected leaves",
            "Apply neem oil or sulfur fungicide",
            "Improve air flow by thinning runners",
            "Renovate strawberry beds after harvest"
        ],
        "chemical_treatments": [
            "Myclobutanil — systemic protection",
            "Captan — contact protectant",
            "Azoxystrobin — strobilurin fungicide"
        ],
        "prevention_tips": [
            "Plant resistant strawberry varieties",
            "Use drip irrigation instead of overhead",
            "Renovate beds annually — thin plants",
            "Apply straw mulch to reduce soil splash"
        ],
        "urgency": "low",
        "spread_risk": "moderate"
    },
}


def get_severity_level(severity_score: float) -> str:
    """Convert numeric severity to category."""
    if severity_score < 30:
        return "low"
    elif severity_score < 65:
        return "moderate"
    return "severe"


def get_treatment(
    disease_name: str,
    severity_score: float = 50.0,
    include_chemical: bool = True,
) -> Dict:
    """
    Get comprehensive treatment recommendation for a disease.
    
    Args:
        disease_name: Name of the detected disease
        severity_score: Severity percentage (0-100)
        include_chemical: Whether to include chemical treatments
        
    Returns:
        Treatment recommendation dictionary
    """
    treatment = TREATMENT_DATABASE.get(disease_name)
    
    if treatment is None:
        return {
            "disease": disease_name,
            "status": "no_data",
            "message": f"No treatment data available for '{disease_name}'. Please consult a local agricultural extension officer.",
        }
    
    severity_level = get_severity_level(severity_score)
    
    result = {
        "disease": disease_name,
        "description": treatment["description"],
        "severity_score": round(severity_score, 1),
        "severity_level": severity_level,
        "severity_assessment": treatment["severity_levels"].get(severity_level, ""),
        "urgency": treatment["urgency"],
        "spread_risk": treatment["spread_risk"],
        "organic_remedies": treatment["organic_remedies"],
        "prevention_tips": treatment["prevention_tips"],
    }
    
    if include_chemical:
        result["chemical_treatments"] = treatment["chemical_treatments"]
    
    # Priority action based on urgency
    if treatment["urgency"] == "critical":
        result["priority_action"] = "⚠️ CRITICAL: Immediate action required. This disease can cause total crop loss. Implement treatments today."
    elif treatment["urgency"] == "high":
        result["priority_action"] = "🔴 HIGH: Begin treatment within 24-48 hours to prevent significant damage."
    elif treatment["urgency"] == "moderate":
        result["priority_action"] = "🟡 MODERATE: Schedule treatment within the next week. Monitor progression daily."
    else:
        result["priority_action"] = "🟢 LOW: Monitor the condition. Apply preventive measures at your convenience."
    
    return result


def get_healthy_tips(crop_name: str) -> Dict:
    """Get maintenance tips for a healthy plant."""
    general_tips = {
        "Apple": ["Continue regular pruning and thinning", "Monitor for pests weekly", "Maintain balanced fertility"],
        "Corn": ["Scout for early disease signs at V8-VT", "Maintain proper nitrogen levels", "Monitor for insect damage"],
        "Grape": ["Train and prune vines properly", "Monitor for powdery mildew in humid weather", "Balance canopy sunlight exposure"],
        "Tomato": ["Stake and prune suckers", "Water consistently at soil level", "Scout weekly for early disease signs"],
        "Potato": ["Hill soil around stems regularly", "Monitor for Colorado potato beetle", "Irrigate evenly to prevent stress"],
        "Pepper": ["Provide consistent watering", "Support plants with stakes", "Watch for aphids and whiteflies"],
        "Strawberry": ["Renovate beds annually", "Remove runners to maintain plant vigor", "Apply straw mulch for fruit protection"],
    }
    
    tips = general_tips.get(crop_name, ["Continue good cultural practices", "Monitor regularly for early disease signs"])
    
    return {
        "status": "healthy",
        "crop": crop_name,
        "message": f"Great news! Your {crop_name} plant appears healthy. Here are tips to keep it that way:",
        "maintenance_tips": tips,
    }
