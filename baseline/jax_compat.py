"""Compatibility shim: brax 0.14.2 (pinned) calls jax.device_put_replicated, which jax 0.12.1
(pinned) removed. Re-add it with the replacement from the JAX pmap migration guide.
Import this module before brax. No installed package is modified."""
import jax
import jax.numpy as jnp


def _device_put_replicated(x, devices):
    devices = list(devices)
    stacked = jax.tree.map(lambda a: jnp.stack([jnp.asarray(a)] * len(devices)), x)
    if len(devices) == 1:
        return jax.device_put(stacked, devices[0])
    mesh = jax.sharding.Mesh(devices, ("d",))
    return jax.device_put(stacked, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("d")))


try:
    jax.device_put_replicated
except AttributeError:
    jax.device_put_replicated = _device_put_replicated
