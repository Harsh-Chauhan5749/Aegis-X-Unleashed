import asyncio
import json
import threading
import queue
from typing import Dict, Any, Generator

from core.data_types import ToolResult
from core.config import AegisXConfig
from utils.ollama_client import OllamaClient
from core.forensic_summary import build_phi3_prompt


def _build_fallback_explanation(
    ensemble_score: float,
    tool_results: Dict[str, ToolResult],
    verdict: str,
    reason: str = "",
) -> str:
    """Deterministic evidence-grounded explanation when Ollama LLM is unavailable."""
    primary_names = ("run_univfd", "run_xception", "run_sbi", "run_freqnet")
    findings = []
    for name in primary_names:
        r = tool_results.get(name)
        if not r or not r.success or r.confidence <= 0.0:
            continue
        label = name.replace("run_", "").upper()
        auth_pct = (1.0 - r.fake_score) * 100.0
        findings.append(f"{label} ({auth_pct:.0f}% authentic)")

    summary_line = (
        f"Ensemble verdict is {verdict} with an overall authenticity score of {ensemble_score:.1%}."
    )
    if findings:
        summary_line += f" Primary AI detectors reported: {', '.join(findings)}."
    if reason:
        summary_line += f" (LLM synthesis unavailable: {reason}; showing automated forensic summary.)"
    return summary_line


async def stream_completion(prompt: str, temperature: float = 0.1, max_tokens: int = 512):
    """
    Asynchronous generator for streaming LLM completion via OllamaClient.
    Used by forensic_summary.py's legacy generate_verdict function.
    """
    agent_config = AegisXConfig().agent
    client = OllamaClient(agent_config)
    q = asyncio.Queue()
    
    async def stream_callback(token: str):
        await q.put(token)
        
    async def run_gen():
        async with client:
            try:
                res = await client.generate(
                    prompt=prompt,
                    stream_callback=stream_callback,
                    use_streaming=True
                )
                if isinstance(res, str) and '"_fallback": true' in res:
                    try:
                        parsed = json.loads(res)
                        await q.put(f"__FALLBACK__: {parsed.get('reasoning', 'LLM unavailable')}")
                    except Exception:
                        await q.put("__FALLBACK__: LLM unavailable")
            except Exception as e:
                await q.put(f"__ERROR__: {str(e)}")
        await q.put(None)
        
    task = asyncio.create_task(run_gen())
    
    while True:
        token = await q.get()
        if token is None:
            break
        elif token.startswith("__FALLBACK__: "):
            yield f"\n[LLM Fallback: {token.replace('__FALLBACK__: ', '')}]"
        elif token.startswith("__ERROR__: "):
            error_msg = token.replace("__ERROR__: ", "")
            yield f"\n[LLM Error: {error_msg}]"
        else:
            yield token
            
    await task


def generate_verdict(
    ensemble_score: float,
    tool_results: Dict[str, ToolResult],
    verdict: str,
) -> Generator[Any, None, str]:
    """
    Generate LLM verdict using OllamaClient with streaming support.
    Bridges asynchronous OllamaClient with the synchronous ForensicAgent.
    """
    prompt = build_phi3_prompt(ensemble_score, tool_results, verdict)
    agent_config = AegisXConfig().agent
    q = queue.Queue()
    
    def async_runner():
        # Create a FRESH event loop in this thread.
        # asyncio.run() raises "This event loop is already running" when called
        # from inside FastAPI's async event loop. Using a new loop in a
        # dedicated thread is the correct bridge pattern.
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            async def run():
                client = OllamaClient(agent_config)
                async with client:
                    streamed_any = False

                    def stream_callback(token: str):
                        nonlocal streamed_any
                        streamed_any = True
                        q.put(token)

                    try:
                        res = await client.generate(
                            prompt=prompt,
                            stream_callback=stream_callback,
                            use_streaming=True
                        )
                        if not streamed_any:
                            reason = ""
                            if isinstance(res, str) and '"_fallback"' in res:
                                try:
                                    reason = json.loads(res).get("reasoning", "")
                                except Exception:
                                    reason = res
                            q.put(f"__FALLBACK__: {reason}")
                    except Exception as e:
                        q.put(f"__ERROR__: {str(e)}")
                q.put(None)

            loop.run_until_complete(run())
        finally:
            loop.close()
        
    t = threading.Thread(target=async_runner, daemon=True)
    t.start()
    
    explanation = ""
    from core.agent import AgentEvent
    while True:
        token = q.get()
        if token is None:
            break
        elif token.startswith("__FALLBACK__: "):
            reason = token.replace("__FALLBACK__: ", "").strip()
            fallback_text = _build_fallback_explanation(ensemble_score, tool_results, verdict, reason=reason)
            explanation += fallback_text
            yield AgentEvent("llm_stream", data={"token": fallback_text})
        elif token.startswith("__ERROR__: "):
            error_msg = token.replace("__ERROR__: ", "").strip()
            fallback_text = _build_fallback_explanation(ensemble_score, tool_results, verdict, reason=error_msg)
            explanation += fallback_text
            yield AgentEvent("llm_stream", data={"token": fallback_text})
        else:
            explanation += token
            yield AgentEvent("llm_stream", data={"token": token})
            
    t.join(timeout=5.0)
    if not explanation.strip():
        fallback_text = _build_fallback_explanation(ensemble_score, tool_results, verdict, reason="empty LLM response")
        explanation = fallback_text
        yield AgentEvent("llm_stream", data={"token": fallback_text})
    return explanation
