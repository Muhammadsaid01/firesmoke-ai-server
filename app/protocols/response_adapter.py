from app.protocols.tcp_protocol import DetectionRequest


class ResponseAdapter:

    @staticmethod
    def build(
        request: DetectionRequest,
        result: dict
    ) -> dict:

        response = {
            "uid": request.uid,
            "kind": request.kind,
            "camera_index": request.camera_index,
            "lane_index": request.lane_index,
            "fname": request.fname,
            "time": request.time
        }

        if not result["success"]:

            response.update({
                "ok": False,
                "error": result["error"],
                "processing_time_ms": result.get(
                    "processing_time_ms", 0
                )
            })

            return response

        fire = result["fire"]
        smoke = result["smoke"]

        response.update({
            "ok": True,

            "detected": (
                fire["detected"]
                or smoke["detected"]
            ),

            "confidence": max(
                fire["confidence"],
                smoke["confidence"]
            ),

            "fire": fire,
            "smoke": smoke,

            "detections": result["detections"],

            "image": result["image"],

            "processing_time_ms": result[
                "processing_time_ms"
            ]
        })

        return response

    @staticmethod
    def error(
        uid: str | None,
        code: str,
        message: str
    ) -> dict:

        return {
            "ok": False,
            "uid": uid,
            "kind": "fire",
            "error": {
                "code": code,
                "message": message
            }
        }