"""What counts toward the prompt limits (milestone "also due": text-only prompt counting).

MAX_PROMPT_CHARS counts text only. Before, a message whose content is a list of parts
was counted as str(list), so an attached image's base64 data counted as prompt text and
any image was refused as "Prompt too long". Images still count toward the budget hold:
a hosted model bills them (about 1,600 tokens for a large image).
"""
import json

from tests.conftest import KEY

AUTH = {"Authorization": f"Bearer {KEY}"}
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 50_000}}


def text(t):
    return {"type": "text", "text": t}


async def post(client, messages, **body):
    return await client.post("/v1/chat/completions", json={"messages": messages, **body}, headers=AUTH)


async def test_a_long_text_prompt_is_refused(make_client):
    client, fake = await make_client({"a": 200})  # MAX_PROMPT_CHARS default 4000
    r = await post(client, [{"role": "user", "content": "x" * 4001}])
    assert r.status_code == 400 and r.json()["error"]["message"] == "Prompt too long" and fake.calls == []
    assert (await post(client, [{"role": "user", "content": "x" * 4000}])).status_code == 200


async def test_an_image_does_not_count_toward_the_prompt_length(make_client):
    client, fake = await make_client({"a": 200})
    r = await post(client, [{"role": "user", "content": [text("What is in this picture?"), IMAGE]}])
    assert r.status_code == 200
    assert fake.bodies[0]["messages"][0]["content"][1] == IMAGE  # sent on unchanged


async def test_text_parts_of_a_list_content_do_count(make_client):
    client, fake = await make_client({"a": 200})
    r = await post(client, [{"role": "user", "content": [text("x" * 2000), IMAGE, text("y" * 2001)]}])
    assert r.status_code == 400 and fake.calls == []


async def test_a_message_without_content_counts_as_nothing(make_client):
    # An assistant turn that only called a tool has content null: that is 0 characters,
    # not the 4 of "None".
    lines = []
    client, _ = await make_client({"a": 200}, log_sink=lines.append, max_prompt_chars=8)
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    messages = [{"role": "user", "content": "abcd"}, {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    assert (await post(client, messages)).status_code == 200


async def test_an_image_still_counts_toward_the_budget_hold(make_client):
    # 1 INR per token: "hi" (1) + 5 completion fits 100 INR; with an image the worst case
    # adds ~1,600 tokens, which doesn't, so the hosted backend is skipped.
    lines = []
    client, fake = await make_client({"a": 200}, daily_inr=100, log_sink=lines.append)
    assert (await post(client, [{"role": "user", "content": "hi"}], max_tokens=5)).status_code == 200
    r = await post(client, [{"role": "user", "content": [text("hi"), IMAGE]}], max_tokens=5)
    assert r.status_code == 429 and fake.calls == ["a.test"]
    assert json.loads(lines[-1])["budget_skipped"] == ["a"]
