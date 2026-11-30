import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
from datetime import datetime

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from travelai_ml.common.schemas import (
    CrowdInputItem, CrowdBatchRequest,
    DelayInputItem, DelayBatchRequest,
    ETAInputItem, ETABatchRequest, LatLonPoint,
    SafetyInputItem, SafetyBatchRequest,
    LastMileInputItem, LastMileBatchRequest,
    RankerItem, JourneyCandidate, RankerBatchRequest,
    FareInputItem, FareBatchRequest,
    ASRRequest, TranslateRequest, TTSRequest, LLMExtractRequest
)
from travelai_ml.serving.app import (
    predict_crowd, predict_delay, predict_eta,
    predict_safety, predict_lastmile, predict_rank, predict_fare,
    process_asr, process_translation, process_tts, process_llm_extract
)

class TravelAIClient:
    """
    Unified Production Client for the TravelAI Multimodal ML Layer.
    Can be imported and called directly in Python without network overhead.
    """
    def __init__(self):
        pass

    # 1. CROWD
    def predict_crowd(
        self,
        city: str,
        route_id: str,
        departure_time: str,
        stop_id: Optional[str] = "PUN:S1",
        stop_sequence: Optional[int] = 5,
        stops_total: Optional[int] = 20,
        prev_bus_gap_min: Optional[float] = 12.0
    ) -> Dict[str, Any]:
        item = CrowdInputItem(
            city=city.lower().strip(), # type: ignore
            route_id=route_id,
            stop_id=stop_id, # type: ignore
            departure_time=departure_time,
            stop_sequence=stop_sequence,
            stops_total=stops_total,
            prev_bus_gap_min=prev_bus_gap_min
        )
        res = predict_crowd(CrowdBatchRequest(items=[item]))
        return res.results[0].model_dump()

    # 2. DELAY
    def predict_delay(
        self,
        city: str,
        mode: str,
        route_id: str,
        from_stop_id: str,
        to_stop_id: str,
        scheduled_travel_min: float,
        scheduled_departure: Optional[str] = None,
        slack_min: Optional[float] = 5.0
    ) -> Dict[str, Any]:
        if scheduled_departure is None:
            scheduled_departure = datetime.now().isoformat()
        item = DelayInputItem(
            city=city.lower().strip(), # type: ignore
            mode=mode.lower().strip(), # type: ignore
            route_id=route_id,
            from_stop_id=from_stop_id,
            to_stop_id=to_stop_id,
            scheduled_departure=scheduled_departure,
            scheduled_travel_min=scheduled_travel_min,
            slack_min=slack_min
        )
        res = predict_delay(DelayBatchRequest(items=[item]))
        return res.results[0].model_dump()

    # 3. ROAD ETA
    def predict_road_eta(
        self,
        city: str,
        vehicle: str,
        origin: Tuple[float, float],
        destination: Tuple[float, float],
        distance_km: float,
        api_eta_min: float,
        departure_time: Optional[str] = None
    ) -> Dict[str, Any]:
        if departure_time is None:
            departure_time = datetime.now().isoformat()
        item = ETAInputItem(
            city=city.lower().strip(), # type: ignore
            vehicle=vehicle.lower().strip(),
            origin=LatLonPoint(lat=origin[0], lon=origin[1]),
            destination=LatLonPoint(lat=destination[0], lon=destination[1]),
            distance_km=distance_km,
            api_eta_min=api_eta_min,
            departure_time=departure_time
        )
        res = predict_eta(ETABatchRequest(items=[item]))
        return res.results[0].model_dump()

    # 4. SAFETY
    def predict_safety(
        self,
        city: str,
        lat: float,
        lon: float,
        time: Optional[str] = None,
        entity_id: Optional[str] = None
    ) -> Dict[str, Any]:
        if time is None:
            time = datetime.now().isoformat()
        item = SafetyInputItem(
            city=city.lower().strip(), # type: ignore
            entity_type="stop",
            entity_id=entity_id,
            polyline=[[lat, lon]],
            time=time
        )
        res = predict_safety(SafetyBatchRequest(items=[item]))
        return res.results[0].model_dump()

    # 5. LAST-MILE
    def predict_lastmile(
        self,
        city: str,
        lat: float,
        lon: float,
        mode: str = "auto",
        time: Optional[str] = None,
        nearest_auto_stand_m: Optional[float] = None
    ) -> Dict[str, Any]:
        if time is None:
            time = datetime.now().isoformat()
        item = LastMileInputItem(
            city=city.lower().strip(), # type: ignore
            point=LatLonPoint(lat=lat, lon=lon),
            mode=mode.lower().strip(), # type: ignore
            time=time,
            nearest_auto_stand_m=nearest_auto_stand_m
        )
        res = predict_lastmile(LastMileBatchRequest(items=[item]))
        return res.results[0].model_dump()

    # 6. FARE
    def calculate_fare(
        self,
        city: str,
        mode: str,
        distance_km: float,
        time: Optional[str] = None,
        from_stop_id: Optional[str] = None,
        to_stop_id: Optional[str] = None
    ) -> Dict[str, Any]:
        if time is None:
            time = datetime.now().isoformat()
        item = FareInputItem(
            city=city.lower().strip(), # type: ignore
            mode=mode.lower().strip(), # type: ignore
            distance_km=distance_km,
            time=time,
            from_stop_id=from_stop_id,
            to_stop_id=to_stop_id
        )
        res = predict_fare(FareBatchRequest(items=[item]))
        return res.results[0].model_dump()

    # 7. RANKER
    def rank_journeys(
        self,
        candidates: List[Dict[str, Any]],
        user_id: str = "user_default"
    ) -> Dict[str, Any]:
        c_objs = [JourneyCandidate(**c) for c in candidates]
        item = RankerItem(user_id=user_id, candidates=c_objs)
        res = predict_rank(RankerBatchRequest(items=[item]))
        return res.results[0].model_dump()

    # 8. ASR
    def transcribe(
        self,
        audio_base64: Optional[str] = None,
        language_hint: str = "auto"
    ) -> Dict[str, Any]:
        req = ASRRequest(audio_base64=audio_base64, language_hint=language_hint)
        return process_asr(req).model_dump()

    # 9. TRANSLATE
    def translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str
    ) -> Dict[str, Any]:
        req = TranslateRequest(text=text, source_language=source_lang, target_language=target_lang)
        return process_translation(req).model_dump()

    # 10. TTS
    def synthesize(
        self,
        text: str,
        language: str = "mr"
    ) -> Dict[str, Any]:
        req = TTSRequest(text=text, language=language)
        return process_tts(req).model_dump()

    # 11. LLM EXTRACT
    def extract_intent(
        self,
        text: str
    ) -> Dict[str, Any]:
        req = LLMExtractRequest(text=text)
        return process_llm_extract(req).model_dump()
