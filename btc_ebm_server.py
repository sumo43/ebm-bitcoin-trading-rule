from flask import Flask, request, jsonify
from flask_cors import CORS
import jax
import jax.numpy as jnp
import numpy as np

from thrml import SpinNode, Block, SamplingSchedule, sample_states
from thrml.models import IsingEBM, IsingSamplingProgram, hinton_init

app = Flask(__name__)
CORS(app)

TIME_STEPS = 30  # predict 30 seconds
DEFAULT_STEP_PCT = 0.001  # each spin step ≈ 0.1% move


def build_price_direction_ising(latest_price, history, volatility, beta_value=1.0):
    """
    EBM over future price direction:
        s_t in {-1, +1}  ≈ sign of price move at second t

    Variables that "make sense":
      - Nodes: s_t = +1 means price up, -1 means price down
      - Edges: encourage temporal correlation of directions
      - Bias:
          * momentum pushes toward recent trend
          * global drift pushes toward long-term up/down
          * volatility weakens coupling, allowing more flips
    """
    nodes = [SpinNode() for _ in range(TIME_STEPS)]
    edges = [(nodes[i], nodes[i + 1]) for i in range(TIME_STEPS - 1)]

    history = np.asarray(history, dtype=np.float32)
    if history.size >= 2:
        # simple momentum: slope over last N points
        window = min(len(history), 20)
        sub = history[-window:]
        momentum = (sub[-1] - sub[0]) / max(1e-6, sub[0])  # pct change
    else:
        momentum = 0.0

    # crude drift: assume BTC has slight upward drift
    drift = 0.0002  # 0.02% / sec drift, just to bias slightly long

    # volatility: estimated/std of last window, default if missing
    vol = float(volatility) if volatility is not None else 0.01

    # Map features → bias and coupling
    momentum_bias = np.clip(momentum * 80.0, -2.0, 2.0)  # trend follower
    drift_bias = np.clip(drift * 5_000.0, -0.5, 0.5)  # tiny tilt up
    base_bias = momentum_bias + drift_bias

    # Exponential decay of bias over horizon (short-term info matters more)
    t = jnp.arange(TIME_STEPS, dtype=jnp.float32)
    decay = jnp.exp(-t / 10.0)
    biases = base_bias * decay

    # Coupling strength shrinks with volatility (more chaotic market → more flips)
    vol_clamped = np.clip(vol, 1e-4, 0.1)
    coupling_strength = 1.5 / (1.0 + 30.0 * vol_clamped)
    weights = jnp.ones(len(edges), dtype=jnp.float32) * coupling_strength

    beta = jnp.array(beta_value, dtype=jnp.float32)

    model = IsingEBM(nodes, edges, biases, weights, beta)

    # Block Gibbs schedule (odd/even)
    free_blocks = [Block(nodes[::2]), Block(nodes[1::2])]
    program = IsingSamplingProgram(model, free_blocks, clamped_blocks=[])

    key = jax.random.key(0)
    k_init, k_samp = jax.random.split(key, 2)
    init_state = hinton_init(k_init, model, free_blocks, ())

    schedule = SamplingSchedule(
        n_warmup=50,
        n_samples=64,  # number of trajectories to sample
        steps_per_sample=2,
    )

    # samples: (n_samples, TIME_STEPS) with spins in {-1, +1}
    samples = sample_states(k_samp, program, schedule, init_state, [], [Block(nodes)])

    return samples, float(latest_price)


def spins_to_price_paths(samples_np, start_price):
    paths = []
    step_pct = 0.01  # or whatever value you're using
    for path in samples_np:
        price = start_price
        traj = [price]

        try:
            for s in path:

                print(s.item())
                delta = step_pct * s.item()  # Fix: Use .item() to get the scalar
                price += delta
                traj.append(price)
            paths.append(traj)
        except Exception as e:
            print(e)
            print(path)
            continue
    return paths


@app.route("/predict", methods=["POST"])
def predict():
    """
    Request JSON:
    {
      "price": 62000.0,
      "history": [ ... last N prices ... ],
      "volatility": 0.01,      # optional, std of returns
      "beta": 1.0              # optional inverse "temperature"
    }
    """
    try:
        data = request.json or {}
        price = float(data.get("price", 60000.0))
        history = data.get("history", [price])
        volatility = data.get("volatility")
        beta = float(data.get("beta", 1.0))

        samples, start_price = build_price_direction_ising(
            latest_price=price,
            history=history,
            volatility=volatility,
            beta_value=beta,
        )

        # samples is usually a jnp.ndarray
        samples_np = np.array(samples, dtype=np.float32)

        # probability that next second is up vs down
        first_step = samples_np[:, 0]
        prob_up = float((first_step > 0).mean())
        prob_down = 1.0 - prob_up

        # convert to price paths
        price_paths = spins_to_price_paths(samples_np, start_price)

        # mean path as "EBM forecast"
        mean_path = np.mean(np.array(price_paths), axis=0).tolist()

        # recommend simple action
        if prob_up > 0.6:
            action = "BUY"
        elif prob_down > 0.6:
            action = "SELL"
        else:
            action = "FLAT"

        return jsonify(
            {
                "status": "success",
                "method": "THRML-Ising-BTC",
                "mean_path": mean_path,  # [p_0, ..., p_30]
                "paths": price_paths[:20],  # subset for viz
                "prob_up": prob_up,
                "prob_down": prob_down,
                "action": action,
            }
        )
    except Exception as e:
        import traceback

        traceback.print_exc()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "BTC EBM server running"})


if __name__ == "__main__":
    print("🚀 Starting BTC EBM server on http://localhost:5002")
    app.run(host="0.0.0.0", port=5002, debug=True)
