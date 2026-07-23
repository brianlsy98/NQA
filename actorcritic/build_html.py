"""Build the self-contained actor-critic HTML notebook."""

from __future__ import annotations

import base64
import builtins
import html
import io
import json
import keyword
import tokenize
from pathlib import Path


ROOT = Path(__file__).resolve().parent
GENERATED = ROOT / "generated"
VIDEO_DIR = GENERATED / "videos"


A2C_CODE = '''@jax.jit
def a2c_update(params, opt_state, batch):
    obs, actions, advantages, returns = batch

    def loss_fn(all_params):
        actor, critic = all_params
        logits = actor_apply(actor, obs)
        values = value_apply(critic, obs).squeeze(-1)
        log_probs = jax.nn.log_softmax(logits)
        probs = jax.nn.softmax(logits)
        chosen_logp = jnp.take_along_axis(
            log_probs, actions[:, None], axis=1
        ).squeeze(1)

        policy_loss = -(
            chosen_logp * jax.lax.stop_gradient(advantages)
        ).mean()
        value_loss = 0.5 * jnp.square(values - returns).mean()
        entropy = -jnp.sum(probs * log_probs, axis=1).mean()
        return policy_loss + 0.5 * value_loss - 0.01 * entropy

    loss, grads = jax.value_and_grad(loss_fn)(params)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state, loss

# Generalized advantage estimation over a synchronous rollout.
gae = jnp.zeros(num_envs)
for t in reversed(range(horizon)):
    nonterminal = 1.0 - done[t]
    delta = reward[t] + gamma * next_value * nonterminal - value[t]
    gae = delta + gamma * gae_lambda * nonterminal * gae
    advantage[t] = gae
    next_value = value[t]

returns = advantage + value'''


PPO_CODE = '''@jax.jit
def ppo_update(params, opt_state, batch):
    obs, actions, old_logp, advantages, returns = batch

    def loss_fn(all_params):
        actor, critic = all_params
        logits = actor_apply(actor, obs)
        values = value_apply(critic, obs).squeeze(-1)
        log_probs = jax.nn.log_softmax(logits)
        probs = jax.nn.softmax(logits)
        chosen_logp = jnp.take_along_axis(
            log_probs, actions[:, None], axis=1
        ).squeeze(1)

        ratio = jnp.exp(chosen_logp - old_logp)
        unclipped = ratio * advantages
        clipped = jnp.clip(ratio, 0.8, 1.2) * advantages
        policy_loss = -jnp.minimum(unclipped, clipped).mean()
        value_loss = 0.5 * jnp.square(values - returns).mean()
        entropy = -jnp.sum(probs * log_probs, axis=1).mean()
        return policy_loss + 0.5 * value_loss - 0.01 * entropy

    loss, grads = jax.value_and_grad(loss_fn)(params)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state, loss

# Reuse one on-policy rollout for four clipped epochs.
for _ in range(4):
    indices = rng.permutation(batch_size)
    for mb in minibatches(indices, size=256):
        params, opt_state, loss = ppo_update(
            params, opt_state,
            (obs[mb], actions[mb], old_logp[mb],
             advantage[mb], returns[mb]),
        )'''


SAC_CODE = '''alpha = 0.15

def critic_loss(q_params, target_q, actor, batch):
    obs, actions, rewards, next_obs, dones = batch
    next_logits = actor_apply(actor, next_obs)
    next_probs = jax.nn.softmax(next_logits)
    next_logp = jax.nn.log_softmax(next_logits)
    next_q = jnp.minimum(
        q_apply(target_q[0], next_obs),
        q_apply(target_q[1], next_obs),
    )
    next_v = jnp.sum(
        next_probs * (next_q - alpha * next_logp), axis=1
    )
    target = rewards + gamma * (1.0 - dones) * next_v

    q1, q2 = q_params
    q1_taken = jnp.take_along_axis(
        q_apply(q1, obs), actions[:, None], axis=1
    ).squeeze(1)
    q2_taken = jnp.take_along_axis(
        q_apply(q2, obs), actions[:, None], axis=1
    ).squeeze(1)
    return jnp.square(q1_taken - target).mean() + \\
           jnp.square(q2_taken - target).mean()

def actor_loss(actor, q_params, obs):
    logits = actor_apply(actor, obs)
    probs = jax.nn.softmax(logits)
    logp = jax.nn.log_softmax(logits)
    q = jax.lax.stop_gradient(jnp.minimum(
        q_apply(q_params[0], obs), q_apply(q_params[1], obs)
    ))
    return jnp.sum(probs * (alpha * logp - q), axis=1).mean()

# Polyak-average both target critics after replay updates.
target_q = jax.tree.map(
    lambda old, new: 0.995 * old + 0.005 * new,
    target_q,
    q_params,
)'''


def data_uri(path: Path, media_type: str) -> str:
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{media_type};base64,{payload}"


def highlight_python(source: str) -> str:
    """Return whitespace-preserving Python HTML with VS Code token classes."""
    lines = source.splitlines(keepends=True)
    if not lines or not lines[-1].endswith(("\n", "\r")):
        lines.append("")
    line_offsets = [0]
    for line in lines:
        line_offsets.append(line_offsets[-1] + len(line))

    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    pieces: list[str] = []
    cursor = 0
    previous_significant = ""
    builtin_names = set(dir(builtins))
    module_names = {"jax", "jnp", "np", "optax", "gym", "rng"}

    for token in tokens:
        token_type, token_text, start, end, _ = token
        start_offset = line_offsets[start[0] - 1] + start[1]
        end_offset = line_offsets[end[0] - 1] + end[1]
        if start_offset < cursor or end_offset <= start_offset:
            continue
        pieces.append(html.escape(source[cursor:start_offset]))
        css_class = ""
        if token_type == tokenize.COMMENT:
            css_class = "tok-comment"
        elif token_type == tokenize.STRING:
            css_class = "tok-string"
        elif token_type == tokenize.NUMBER:
            css_class = "tok-number"
        elif token_type == tokenize.NAME:
            if keyword.iskeyword(token_text):
                css_class = "tok-keyword"
            elif previous_significant in {"def", "class"}:
                css_class = "tok-function"
            elif token_text in module_names:
                css_class = "tok-module"
            elif token_text in builtin_names:
                css_class = "tok-builtin"
        escaped = html.escape(token_text)
        pieces.append(
            f'<span class="{css_class}">{escaped}</span>' if css_class else escaped
        )
        cursor = end_offset
        if token_type not in {
            tokenize.NL,
            tokenize.NEWLINE,
            tokenize.INDENT,
            tokenize.DEDENT,
            tokenize.COMMENT,
        }:
            previous_significant = token_text
    pieces.append(html.escape(source[cursor:]))
    return "".join(pieces)


def load_results() -> dict[str, object]:
    datasets = []
    for filename in ("results.json", "mountaincar_results.json"):
        dataset = json.loads((GENERATED / filename).read_text(encoding="utf-8"))
        for result in dataset["results"]:
            result.pop("states", None)
            result["environment"] = dataset["environment"]
        datasets.append(dataset)
    return {"datasets": datasets}


def main() -> None:
    template = (ROOT / "index.template.html").read_text(encoding="utf-8")
    replacements = {
        "__RESULTS_JSON__": json.dumps(load_results(), separators=(",", ":")),
        "__A2C_CODE__": highlight_python(A2C_CODE),
        "__PPO_CODE__": highlight_python(PPO_CODE),
        "__SAC_CODE__": highlight_python(SAC_CODE),
        "__CARTPOLE_SOURCE__": html.escape(
            (ROOT / "train_cartpole.py").read_text(encoding="utf-8")
        ),
        "__MOUNTAINCAR_SOURCE__": html.escape(
            (ROOT / "train_mountaincar.py").read_text(encoding="utf-8")
        ),
    }
    for stem in (
        "cartpole_a2c", "cartpole_ppo", "cartpole_sac",
        "mountaincar_a2c", "mountaincar_ppo", "mountaincar_sac",
    ):
        key = stem.upper()
        replacements[f"__{key}_VIDEO__"] = data_uri(VIDEO_DIR / f"{stem}.mp4", "video/mp4")
        replacements[f"__{key}_POSTER__"] = data_uri(VIDEO_DIR / f"{stem}.jpg", "image/jpeg")

    for token, value in replacements.items():
        if template.count(token) != 1:
            raise ValueError(f"Expected exactly one {token} placeholder")
        template = template.replace(token, value)

    output = ROOT / "index.html"
    output.write_text(template, encoding="utf-8")
    print(f"Wrote {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
