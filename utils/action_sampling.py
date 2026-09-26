"""Best-of-N one-step actions with their corresponding policy noise."""
import jax
import jax.numpy as jnp


def sample_best_actions(agent, observations, rng, width, actor_name, critic_name):
    n = agent.config.get('best_of_n', 1)
    if n == 1:
        noise = jax.random.normal(rng, observations.shape[:-1] + (width,))
        actions = jnp.clip(agent.network.select(actor_name)(observations, noise), -1, 1)
        return actions, noise
    noise = jax.random.normal(rng, observations.shape[:-1] + (n, width))
    obs = jnp.broadcast_to(observations[..., None, :], observations.shape[:-1] + (n, observations.shape[-1]))
    actions = jnp.clip(agent.network.select(actor_name)(obs, noise), -1, 1)
    scores = agent.network.select(critic_name)(obs, actions).mean(axis=0)
    index = jnp.argmax(scores, axis=-1)[..., None, None]
    return (jnp.take_along_axis(actions, index, axis=-2).squeeze(-2),
            jnp.take_along_axis(noise, index, axis=-2).squeeze(-2))
