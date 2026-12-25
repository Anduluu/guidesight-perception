"""Scene description: validation, prompt rules, transport errors, rate limit, no leaked secrets.

Only `HTTPSConnection` is mocked; the key is fake and nothing reaches the network.
"""
import asyncio
import base64
import json
from unittest import TestCase
from unittest.mock import MagicMock, patch

from guidesight import scene as vlm

KEY = "fake-dashscope-key-0123"
SECRET_QUESTION = "secret-question-probe"


def jpeg_b64(size=64):
    return base64.b64encode(b"\xff\xd8" + b"\x00" * (size - 4) + b"\xff\xd9").decode()


def completion(text="前方有一辆车。", usage=True):
    data = {"choices": [{"message": {"role": "assistant", "content": text}}]}
    if usage:
        data["usage"] = {"prompt_tokens": 321, "completion_tokens": 18}
    return json.dumps(data).encode()


def fake_connection(status=200, body=None):
    payload = completion() if body is None else body
    connection = MagicMock()
    connection.getresponse.return_value.status = status
    connection.getresponse.return_value.read.side_effect = lambda amt=-1: payload[:amt]
    return MagicMock(return_value=connection), connection


def scene(**extra):
    return {"image_jpeg_base64": jpeg_b64(), "language": "zh-CN", **extra}


@patch.dict("os.environ", {"DASHSCOPE_API_KEY": KEY})
class VlmServiceTests(TestCase):

    def setUp(self):
        vlm.request_times.clear()

    def test_validation(self):
        result = vlm.validate_scene_request(
            scene(
                question="  前面是什么？ ",
                objects=[
                    {
                        "label": " car ",
                        "confidence": 0.876,
                        "distance_m": 2.349,
                        "direction": None,
                        "risk_level": "high",
                        "motion_state": None,
                        "track_id": 7,
                    },
                    {"label": "person", "distance_m": None},
                    {"label": "cat", "distance_m": 0.04},
                ],
            )
        )
        self.assertEqual(result["question"], "前面是什么？")
        self.assertEqual(
            result["objects"],
            [
                {
                    "label": "car",
                    "confidence": 0.876,
                    "distance_m": 2.349,
                    "risk_level": "high",
                    "track_id": 7,
                },
                {"label": "person"},
                {"label": "cat", "distance_m": 0.04},
            ],
        )
        self.assertEqual(vlm.validate_scene_request(scene())["objects"], [])
        self.assertIsNone(vlm.validate_scene_request(scene(question=None))["question"])
        edge = base64.b64encode(b"\xff\xd8" + b"0" * (1048576 - 4) + b"\xff\xd9").decode()
        self.assertEqual(
            vlm.validate_scene_request({"image_jpeg_base64": edge, "language": "en-US"})[
                "language"
            ],
            "en-US",
        )

    def test_prompt_has_no_invented_distance(self):
        normalized = vlm.validate_scene_request(
            scene(objects=[{"label": "car", "distance_m": 4.0}, {"label": "tree"}])
        )
        messages = vlm.build_messages(normalized)
        system = messages[0]["content"]
        user = messages[1]["content"]
        self.assertEqual(user[0]["type"], "image_url")
        self.assertTrue(user[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        text = user[1]["text"]
        self.assertIn("Simplified Chinese", system)
        self.assertIn("never say how far or near it is", system)
        self.assertIn("Movement comes only from motion_state", system)
        self.assertIn("Never estimate distances", system)
        objects = json.loads(text.split("none provided): ", 1)[1])
        self.assertEqual(objects, [{"label": "car", "distance_m": 4.0}, {"label": "tree"}])
        self.assertEqual(text.count("distance_m"), 2)  # one header mention + one object field
        self.assertIn("Describe the scene ahead.", text)
        empty = vlm.build_messages(vlm.validate_scene_request(scene(language="en-US")))
        self.assertIn("English", empty[0]["content"])
        self.assertTrue(empty[1]["content"][1]["text"].endswith("provided): []"))

    def test_transport_contract(self):
        constructor, connection = fake_connection()
        env = {"DASHSCOPE_HOST": "dashscope.aliyuncs.com", "VLM_MODEL": "qwen-vl-test"}
        with (
            patch.dict("os.environ", env),
            patch("guidesight.scene.http.client.HTTPSConnection", constructor),
        ):
            result = vlm.describe_scene(vlm.validate_scene_request(scene()), "rid")
        constructor.assert_called_once_with("dashscope.aliyuncs.com", timeout=20)
        method, path = connection.request.call_args.args
        kwargs = connection.request.call_args.kwargs
        self.assertEqual((method, path), ("POST", "/compatible-mode/v1/chat/completions"))
        self.assertEqual(kwargs["headers"]["Authorization"], f"Bearer {KEY}")
        self.assertNotIn(KEY, kwargs["body"])
        body = json.loads(kwargs["body"])
        self.assertEqual(body["model"], "qwen-vl-test")
        self.assertEqual((body["max_tokens"], body["temperature"]), (200, 0.2))
        self.assertIs(body["enable_thinking"], False)
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertEqual(result["model"], "qwen-vl-test")
        connection.close.assert_called_once()
        connection.getresponse.return_value.read.assert_called_once_with(262145)
        self.assertEqual(vlm.vlm_slots._value, 2)

    def test_status_mapping(self):
        constructor, connection = fake_connection(status=500)
        with patch("guidesight.scene.http.client.HTTPSConnection", constructor):
            with self.assertRaises(vlm.SceneError) as caught:
                vlm.describe_scene(vlm.validate_scene_request(scene()), "rid")
        self.assertEqual(caught.exception.code, "vlm_upstream_error")
        self.assertEqual(connection.request.call_count, 1)
        connection.close.assert_called_once()
        self.assertEqual(vlm.vlm_slots._value, 2)

    def test_response_errors(self):
        parsed = scene()
        cases = {
            b"not json": "vlm_invalid_response",
            b"[]": "vlm_invalid_response",
            b'{"choices":[]}': "vlm_invalid_response",
            completion("   "): "vlm_invalid_response",
            json.dumps(
                {"choices": [{"message": {"content": [1]}}]}
            ).encode(): "vlm_invalid_response",
            b"x" * (vlm.MAX_RESPONSE_BYTES + 1): "vlm_response_too_large",
        }
        for body, code in cases.items():
            vlm.request_times.clear()
            constructor, _ = fake_connection(body=body)
            with patch("guidesight.scene.http.client.HTTPSConnection", constructor):
                with self.assertRaises(vlm.SceneError) as caught:
                    vlm.describe_scene(vlm.validate_scene_request(parsed), "rid")
            self.assertEqual((caught.exception.code, caught.exception.status), (code, 502))
        constructor, _ = fake_connection(body=completion(usage=False))
        with patch("guidesight.scene.http.client.HTTPSConnection", constructor):
            result = vlm.describe_scene(vlm.validate_scene_request(parsed), "rid")
        self.assertEqual(result["usage"], {"input_tokens": None, "output_tokens": None})

    def test_transport_errors(self):
        for error, code, status in [
            (TimeoutError("slow"), "vlm_timeout", 504),
            (ConnectionResetError("reset"), "vlm_upstream_error", 502),
        ]:
            constructor, connection = fake_connection()
            connection.request.side_effect = error
            with patch("guidesight.scene.http.client.HTTPSConnection", constructor):
                with self.assertRaises(vlm.SceneError) as caught:
                    vlm.describe_scene(vlm.validate_scene_request(scene()), "rid")
            self.assertEqual((caught.exception.code, caught.exception.status), (code, status))
            self.assertEqual(connection.request.call_count, 1)
            self.assertEqual(vlm.vlm_slots._value, 2)

    def test_rate_and_capacity(self):
        parsed = vlm.validate_scene_request(scene())
        constructor, _ = fake_connection()
        with patch("guidesight.scene.http.client.HTTPSConnection", constructor):
            for _ in range(10):
                vlm.describe_scene(parsed, "rid")
            with self.assertRaises(vlm.SceneError) as caught:
                vlm.describe_scene(parsed, "rid")
            self.assertEqual(
                (caught.exception.code, caught.exception.status), ("vlm_rate_limit", 429)
            )
            self.assertEqual(constructor.call_count, 10)
            vlm.request_times.clear()
            self.assertTrue(vlm.vlm_slots.acquire(blocking=False))
            self.assertTrue(vlm.vlm_slots.acquire(blocking=False))
            try:
                with self.assertRaises(vlm.SceneError) as caught:
                    vlm.describe_scene(parsed, "rid")
                self.assertEqual(
                    (caught.exception.code, caught.exception.status), ("vlm_capacity", 429)
                )
            finally:
                vlm.vlm_slots.release()
                vlm.vlm_slots.release()
            self.assertEqual(constructor.call_count, 10)
            self.assertEqual(len(vlm.request_times), 0)

    def test_missing_or_bad_config(self):
        parsed = vlm.validate_scene_request(scene())
        constructor, _ = fake_connection()
        bad_envs = [
            {"DASHSCOPE_API_KEY": "  "},
            {"DASHSCOPE_HOST": "https://dashscope.aliyuncs.com"},
            {"DASHSCOPE_HOST": "evil.example/path"},
            {"DASHSCOPE_HOST": "host:8080"},
            {"VLM_MODEL": "bad model!"},
        ]
        for env in bad_envs:
            with (
                patch.dict("os.environ", env),
                patch("guidesight.scene.http.client.HTTPSConnection", constructor),
            ):
                with self.assertRaises(vlm.SceneError) as caught:
                    vlm.describe_scene(parsed, "rid")
            self.assertEqual(
                (caught.exception.code, caught.exception.status), ("vlm_not_configured", 503)
            )
        constructor.assert_not_called()

    def test_key_not_in_logs_or_response(self):
        constructor, _ = fake_connection()
        with (
            self.assertLogs("guidesight", level="INFO") as logs,
            patch("guidesight.scene.http.client.HTTPSConnection", constructor),
        ):
            parsed = vlm.validate_scene_request(
                scene(question=SECRET_QUESTION, objects=[{"label": "car"}])
            )
            vlm.describe_scene(parsed, "rid123")
            constructor.return_value.getresponse.return_value.status = 401
            with self.assertRaises(vlm.SceneError):
                vlm.describe_scene(parsed, "rid456")
            constructor.return_value.request.side_effect = ConnectionResetError(KEY)
            with self.assertRaises(vlm.SceneError):
                vlm.describe_scene(parsed, "rid789")
        output = "\n".join(logs.output)
        for secret in (KEY, SECRET_QUESTION, parsed["image"], "前方有一辆车"):
            self.assertNotIn(secret, output)
        self.assertIn("id=rid123", output)
        self.assertIn("input_tokens=321 output_tokens=18 objects=1", output)


def box(**extra):
    return {"class_id": 0, "label": "person", "score": 0.9, "xyxy": [0, 0, 10, 10],
            "distance_m": 3, "track_id": 7, "motion_state": "approaching",
            "relative_speed_mps": -1, "smoothed_distance_m": 3, "direction": "front",
            "ttc_sec": 2, "risk_score": 80, "risk_level": "high", "alert_priority": 3,
            "alert_required": True, "risk_reasons": ["x"], **extra}


class BoxesToObjectsTests(TestCase):

    def test_mapping_and_omission(self):
        self.assertEqual(
            vlm.boxes_to_objects([box()])[0],
            {"label": "person", "confidence": 0.9, "distance_m": 3, "direction": "front",
             "risk_level": "high", "motion_state": "approaching", "track_id": 7},
        )
        self.assertEqual(
            vlm.boxes_to_objects([{"label": "car", "score": 0.5}]),
            [{"label": "car", "confidence": 0.5}],
        )
        smoothed_only = {"label": "car", "score": 0.5, "smoothed_distance_m": 2.0}
        self.assertEqual(
            vlm.boxes_to_objects([smoothed_only]), [{"label": "car", "confidence": 0.5}]
        )
        loose = box(distance_m=0, direction="up", risk_level=None, motion_state="x", track_id=-1)
        self.assertEqual(vlm.boxes_to_objects([loose]), [{"label": "person", "confidence": 0.9}])
        self.assertNotIn("distance_m", vlm.boxes_to_objects([box(distance_m=True)])[0])
        self.assertNotIn("track_id", vlm.boxes_to_objects([box(track_id=True)])[0])
        bad = [{"label": "", "score": 0.5}, {"label": "x" * 41, "score": 0.5}, None, "x",
               {"label": "a", "score": 1.5}, {"label": "a"}, {"label": "a", "score": True},
               {"label": "a\x00b", "score": 0.5}, {"label": "  ", "score": 0.5}]
        self.assertEqual(vlm.boxes_to_objects(bad), [])
        for item in vlm.boxes_to_objects([box(), box(label=" bike ", distance_m=0.0001)]):
            vlm.validate_scene_request(scene(objects=[item]))  # every mapped box must be accepted

    def test_ranking_and_truncation(self):
        ranked = vlm.boxes_to_objects([
            box(label="far", alert_priority=0, distance_m=9),
            box(label="nodist", alert_priority=0, distance_m=None),
            box(label="near", alert_priority=0, distance_m=1),
            box(label="urgent", alert_priority=4, distance_m=20),
        ])
        self.assertEqual([item["label"] for item in ranked], ["urgent", "near", "far", "nodist"])
        ties = vlm.boxes_to_objects([
            box(label="a", distance_m=2, score=0.5), box(label="b", distance_m=2, score=0.9),
            box(label="c", distance_m=2, score=0.9),
        ])
        self.assertEqual([item["label"] for item in ties], ["b", "c", "a"])
        many = [box(label=f"l{i}", distance_m=i + 1, alert_priority=0) for i in range(120)]
        out = vlm.boxes_to_objects(many)
        self.assertEqual((len(out), out[0]["label"], len(many)), (vlm.MAX_OBJECTS, "l0", 120))

    def test_invalid_input(self):
        for value in (None, {"label": "a"}, "abc", 5):
            self.assertEqual(vlm.boxes_to_objects(value), [])
        self.assertEqual(vlm.boxes_to_objects(()), [])


@patch.dict("os.environ", {"DASHSCOPE_API_KEY": KEY})
class DescribeHelperTests(TestCase):

    def setUp(self):
        vlm.request_times.clear()

    def test_default_model(self):
        self.assertEqual(vlm.DEFAULT_MODEL, "qwen3-vl-plus")

    def test_describe_success(self):
        constructor, connection = fake_connection()
        jpeg = base64.b64decode(jpeg_b64())
        with patch("guidesight.scene.http.client.HTTPSConnection", constructor):
            result = asyncio.run(vlm.describe(jpeg, [box()], "前面有什么？", "en-US"))
            again = asyncio.run(vlm.describe(jpeg, None, request_id="fixed"))
        self.assertEqual(
            set(result), {"text", "model", "language", "elapsed_ms", "usage", "request_id"}
        )
        self.assertRegex(result["request_id"], r"^[0-9a-f]{12}$")
        self.assertEqual(again["request_id"], "fixed")
        self.assertEqual((result["text"], result["language"]), ("前方有一辆车。", "en-US"))
        self.assertEqual(result["usage"], {"input_tokens": 321, "output_tokens": 18})
        body = json.loads(connection.request.call_args_list[0].kwargs["body"])
        user = body["messages"][1]["content"]
        self.assertIn(jpeg_b64(), user[0]["image_url"]["url"])
        self.assertIn("前面有什么？", user[1]["text"])
        self.assertIn('"label":"person"', user[1]["text"])
        empty = json.loads(connection.request.call_args_list[1].kwargs["body"])
        self.assertTrue(empty["messages"][1]["content"][1]["text"].endswith("provided): []"))

    def test_describe_errors_propagate(self):
        jpeg = base64.b64decode(jpeg_b64())
        constructor, connection = fake_connection(status=500)
        with patch("guidesight.scene.http.client.HTTPSConnection", constructor):
            for args, code in [
                ((b"not a jpeg",), "invalid_image"),
                (("text",), "invalid_image"),
                ((jpeg, None, "  "), "invalid_scene_input"),
                ((jpeg, None, None, "fr-FR"), "invalid_scene_input"),
            ]:
                with self.assertRaises(vlm.SceneError) as caught:
                    asyncio.run(vlm.describe(*args))
                self.assertEqual(caught.exception.code, code)
            constructor.assert_not_called()
            with self.assertRaises(vlm.SceneError) as caught:
                asyncio.run(vlm.describe(jpeg))
            self.assertEqual(
                (caught.exception.code, caught.exception.status), ("vlm_upstream_error", 502)
            )
            self.assertEqual(connection.request.call_count, 1)
        with patch.dict("os.environ", {"DASHSCOPE_API_KEY": ""}):
            with self.assertRaises(vlm.SceneError) as caught:
                asyncio.run(vlm.describe(jpeg))
            self.assertEqual(caught.exception.code, "vlm_not_configured")

    def test_describe_sync(self):
        constructor, _ = fake_connection()
        jpeg = base64.b64decode(jpeg_b64())
        with patch("guidesight.scene.http.client.HTTPSConnection", constructor):
            result = vlm.describe_sync(jpeg, [box()], language="zh-CN")
            self.assertEqual(result["model"], vlm.DEFAULT_MODEL)
            self.assertIn("request_id", result)

            async def inside_loop():
                return vlm.describe_sync(jpeg)

            with self.assertRaises(RuntimeError):
                asyncio.run(inside_loop())
        self.assertEqual(constructor.call_count, 1)
