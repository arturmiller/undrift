"""Motions of your own, for robots without an IMU."""

import numpy as np
import pytest

from undrift import (
    GPS,
    IMU,
    Coasting,
    Compass,
    FlatGround,
    Message,
    Motion,
    NoSideSlip,
    Particles,
    Robot,
    Start,
    State,
    Vector,
    Wheels,
    sim,
    so3_exp,
    symbolic,
)
from undrift.motion import ModelStep, StrapdownMotion


class Driven(Motion):
    """The wheels do what they are told."""

    dim = 2
    noise = (0.03, 0.02)

    @staticmethod
    def f(x, u, dt):
        roll_rate, pitch_rate, _ = x.angular_velocity_b
        return x.driven(np.array([roll_rate, pitch_rate, u[1]]), np.array([u[0], 0, 0]), dt)


class Boat(Motion):
    """Thrust against the drag of the water."""

    dim = 2
    noise = (0.05, 0.02)
    accel_noise = (0.1, 0.5, 0.1)
    drag = Vector(1, start=0.3, drift=1e-3)

    @staticmethod
    def f(x, u, dt, drag):
        roll_rate, pitch_rate, _ = x.angular_velocity_b
        accel_b = np.array([u[0], 0, 0]) - drag * x.velocity_b()
        return x.accelerated(np.array([roll_rate, pitch_rate, u[1]]), accel_b, dt)


class Current(Motion):
    """All at once: two half steps, a decision, a setting, and a current that fades by itself."""

    dim = 1
    noise = 0.1
    current_w = Vector(2, start=0.3, drift=0.01)

    @staticmethod
    def f(x, u, dt, current_w, drag=0.3):
        w_b = x.angular_velocity_b
        x = x.accelerated(w_b, -drag * x.velocity_b(), dt / 2)
        x = x.accelerated(w_b, (u[0], 0, 0) if u[0] > 0 else (0, 0, 0), dt / 2)
        moved = x["position_w"] + dt * np.append(current_w, 0.0)
        return x.replace(position_w=moved, current_w=(1 - dt / 100) * current_w)


class Unreadable(Boat):
    @staticmethod
    def f(x, u, dt, drag):
        v_b = x.velocity_b()
        accel_b = np.array([u[0], 0, 0]) - drag * float(np.linalg.norm(v_b)) * v_b
        return x.accelerated(x.angular_velocity_b, accel_b, dt)


def robot(motion=None, *more, **gps):
    return Robot(GPS("/fix", at=(0.6, 0, 0.8), **gps), FlatGround(), *more, motion=motion)


def some_state(motion, seed=0):
    x = robot(motion, offset=2.0).estimator(Start(velocity=(1, 2, 0.3))).x
    return x.plus(np.random.default_rng(seed).normal(size=x.dim) * 0.5)


def made(kind):
    return kind("/u") if kind.dim else kind()


@pytest.mark.parametrize("kind", [Driven, Boat, Current, Coasting])
@pytest.mark.parametrize("sign", [1, -1])
def test_exact_derivative_matches_numeric(kind, sign):
    motion, u = made(kind), sign * np.array([0.8, 0.3])[: kind.dim]
    x = some_state(motion)
    step = ModelStep(motion, 0.07, u)
    step(x)  # sets u and dt
    exact = symbolic.jacobian(motion, x)
    assert exact.shape == (x.dim, x.dim + motion.dim)
    np.testing.assert_allclose(exact, motion.numeric_jacobian(x), atol=1e-7)
    np.testing.assert_array_equal(step.jacobian(x), exact[:, : x.dim])
    np.testing.assert_array_equal(motion.u, u)


@pytest.mark.parametrize("kind", [Driven, Boat, Current, Unreadable])
def test_many_states_at_once(kind):
    motion = made(kind)
    x = some_state(motion)
    many = x.plus(np.random.default_rng(1).normal(size=(9, x.dim)) * 0.3)
    step = ModelStep(motion, 0.07, np.array([0.8, 0.3])[: kind.dim])
    after, F = step(many), step.jacobian(many)
    for i in range(9):
        one = many.pick(i)
        np.testing.assert_allclose(after.pick(i).minus(step(one)), 0, atol=1e-12)
        np.testing.assert_allclose(F[i], step.jacobian(one), atol=1e-9)


def test_what_cannot_be_read_is_derived_numerically():
    motion = Unreadable("/u")
    x = some_state(motion)
    step = ModelStep(motion, 0.07, np.array([0.8, 0.3]))
    step(x)
    assert symbolic.jacobian(motion, x) is None
    np.testing.assert_allclose(step.jacobian(x), motion.numeric_jacobian(x)[:, : x.dim])


def test_a_turn_of_everything_changes_nothing():
    """The motion cannot know which way is north, so F for it has to be exactly zero."""
    motion = Boat("/u")
    x = some_state(motion)
    F = ModelStep(motion, 0.07, np.array([0.8, 0.3])).jacobian(x)
    assert not np.any(F[3:6, 0:3])


def test_accelerated_is_what_an_imu_does():
    x = Robot(IMU("/imu", at=(0, 0, 0))).estimator(Start(velocity=(1, 2, 3), yaw_deg=40)).x
    turn_b, accel_b = np.array([0.3, -0.2, 0.9]), np.array([0.5, 1.0, 0.2])
    turned = so3_exp(turn_b * 0.005)  # an IMU has the axes of the middle of the step
    reading = np.r_[turn_b, turned.T @ (accel_b + x.C_wb.T @ [0, 0, 9.81])]
    y = StrapdownMotion(reading, 0.01)(x)
    np.testing.assert_allclose(x.accelerated(turn_b, accel_b, 0.01).minus(y), 0, atol=1e-12)


def test_an_imu_that_turns_all_the_time():
    """Long steps are as good as short ones, although gravity turns around the robot."""
    x = Robot(IMU("/imu", at=(0, 0, 0))).estimator(Start()).x
    turn_b = np.array([0.6, 0.0, 0.0])
    for _ in range(100):  # one second at rest, but rolling
        middle = x.C_wb @ so3_exp(turn_b * 0.005)
        x = StrapdownMotion(np.r_[turn_b, middle.T @ [0, 0, 9.81]], 0.01)(x)
    np.testing.assert_allclose(x.velocity_w(), 0, atol=1e-9)


def test_driven_makes_a_circle():
    x = some_state(None)
    x = x.replace(C_wb=np.eye(3), position_w=(0, 0, 0))
    for _ in range(100):
        x = x.driven((0, 0, 2 * np.pi / 10), (1, 0, 0), 0.1)
    np.testing.assert_allclose(x.position_w(), 0, atol=1e-9)
    np.testing.assert_allclose(x.C_wb, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(x.angular_velocity_b, (0, 0, 2 * np.pi / 10))


def test_replace():
    x = some_state(Boat("/u", drag=0))
    assert "drag" not in x.layout
    y = x.replace(drag=0.7)  # it is switched off, and stays so
    np.testing.assert_array_equal(y.vector, x.vector)
    with pytest.raises(KeyError, match="'speed' is no part of the state"):
        x.replace(speed=1)
    y = x.replace(C_wb=so3_exp(np.array([0, 0, 0.1])) @ x.C_wb, velocity_w=(1, 2, 3))
    np.testing.assert_allclose(y.velocity_w(), (1, 2, 3))
    np.testing.assert_allclose(y.minus(x)[:3], (0, 0, 0.1), atol=1e-12)


def test_noise_of_the_input_does_not_depend_on_the_length_of_the_steps():
    motion = Driven("/u", accel_noise=0, turn_noise=0, turn_std=0.001)
    x = robot(motion).estimator(Start(velocity=(1, 0, 0))).x
    drift = np.zeros(x.dim)

    def sigma_after(seconds, steps):
        P_xx, y = np.zeros((x.dim, x.dim)), x
        step = ModelStep(motion, seconds / steps, np.array([1.0, 0.0]))
        for _ in range(steps):
            F = step.jacobian(y)
            P_xx, y = F @ P_xx @ F.T + step.noise(y, drift), step(y)
        return np.sqrt(np.diag(P_xx))

    for steps in (10, 100):
        sigma = sigma_after(4.0, steps)
        assert sigma[6] == pytest.approx(0.03 * 2, rel=0.01)  # forward, noise * sqrt(time)
        assert sigma[2] == pytest.approx(0.02 * 2, rel=0.01)  # heading
        assert sigma[7] == pytest.approx(0.02 * np.sqrt(4**3 / 3), rel=0.02)  # sideways


# ---------------------------------------------------------------- whole drives

DRAG = 0.4
RATES = {"/fix": 1, "/compass": 5}


def recorded(truth, kind, seed=0, gap=(np.inf, np.inf)):
    """Messages of GPS and compass, and what was told to the motors."""
    rng = np.random.default_rng([seed, 9])
    works = {"/fix": lambda t, x: not gap[0] < t < gap[1]}
    messages = sim.record(rover(None), truth, RATES, seed, works)
    for t in np.arange(0, truth.t[-1] - 0.05, 0.1):
        now, soon = truth.state(t), truth.state(t + 0.01)
        first = speed = now.velocity_b()[0]
        if kind is Boat:
            first = (soon.velocity_b()[0] - speed) / 0.01 + DRAG * speed
        u = np.array([first, now.angular_velocity_b[2]])
        noise = rng.normal(size=2) * kind.noise * np.sqrt(10)
        messages.append(Message(t, "/motors", u + noise))
    return sorted(messages, key=lambda m: m.t)


def rover(motion):
    return robot(motion, NoSideSlip(at=(0, 0, 0)), Compass("/compass"))


@pytest.fixture(scope="module")
def truth():
    return sim.rover_drive(60)


@pytest.mark.parametrize("kind", [Driven, Boat])
def test_knowing_the_motors_helps_while_there_is_no_gps(truth, kind):
    def largest_error(motion):
        track = rover(motion).run(messages, start)
        return sim.position_error(track, truth)[(track.t > 30) & (track.t < 50)].max()

    with_it, without = [], []
    for seed in range(4):
        messages, start = recorded(truth, kind, seed, (30, 50)), sim.uncertain_start(truth, seed)
        with_it.append(largest_error(kind("/motors")))
        messages = [m for m in messages if m.topic != "/motors"]
        without.append(largest_error(None))
    assert np.mean(with_it) < 1.3
    assert np.mean(without) > 2.5


@pytest.mark.parametrize("kind", [Driven, Boat])
def test_it_is_honest(truth, kind):
    values = []
    for seed in range(8):
        track = rover(kind("/motors")).run(
            recorded(truth, kind, seed), sim.uncertain_start(truth, seed)
        )
        values.append(sim.consistency(track, truth, [20, 30, 40, 55]))
    assert 0.4 < np.mean(values) < 1.4


@pytest.mark.parametrize("filter", ["ukf", Particles(n=30)])
def test_other_filters_find_the_drag_too(truth, filter):
    messages, start = recorded(truth, Boat), sim.uncertain_start(truth)
    track = rover(Boat("/motors")).run(messages, start, filter)
    assert sim.rms(track, truth) < 0.8
    x, P_xx = track.estimates[-1][1:]
    where = x.layout["drag"]
    assert x["drag"][0] == pytest.approx(DRAG, abs=3 * np.sqrt(P_xx[where, where][0, 0]))
    assert P_xx[where, where][0, 0] < 0.05**2


def test_smoothing(truth):
    messages, start = recorded(truth, Boat, gap=(30, 50)), sim.uncertain_start(truth)
    run, smooth = (getattr(rover(Boat("/motors")), how)(messages, start)
                   for how in ("run", "smooth"))  # fmt: skip
    np.testing.assert_array_equal(run.t, smooth.t)
    assert sim.rms(smooth, truth, 0) < 0.6 * sim.rms(run, truth, 0)


def test_late_messages_are_put_where_they_belong(truth):
    messages, start = recorded(truth, Driven)[:300], sim.uncertain_start(truth)
    late = {"/motors": 0.33, "/fix": 0.52, "/compass": 0}
    shuffled = sorted(messages, key=lambda m: m.t + late[m.topic])
    assert shuffled != messages
    in_time, late = (rover(Driven("/motors")).run(m, start) for m in (messages, shuffled))
    assert late.late_messages == 0
    a, b = in_time.estimates[-1], late.estimates[-1]
    assert a.t == b.t
    # Not quite the same, because corrections at the same time are applied as they arrive
    np.testing.assert_allclose(a.x.minus(b.x), 0, atol=1e-3)
    np.testing.assert_allclose(a.P_xx, b.P_xx, atol=1e-5)


# ---------------------------------------------------------------- input, steps, mistakes


def test_the_input_counts_until_the_next_message():
    class Straight(Motion):
        dim = 1
        noise = 0.1

        @staticmethod
        def f(x, u, dt):
            steps.append(float(dt))
            return x.driven((0, 0, 0), np.array([1.0, 0, 0]) * u[0], dt)

    steps = []
    estimator = robot(Straight("/speed")).estimator(Start())
    begin = estimator.process(Message(0.0, "/speed", [2.0]))[0].x["position_w"]
    end = estimator.process(Message(1.0, "/speed", 5.0))[0].x["position_w"]
    np.testing.assert_allclose(end - begin, (2, 0, 0), atol=1e-12)
    assert max(steps) <= 0.1 + 1e-9  # a long time is divided
    assert estimator.process(Message(1.5, "/speed", [np.nan])) == []  # is not used
    end = estimator.process(Message(2.0, "/speed", [0.0]))[0].x["position_w"]
    np.testing.assert_allclose(end - begin, (7, 0, 0), atol=1e-12)
    with pytest.raises(ValueError, match="/speed has 2 values, not 1"):
        estimator.process(Message(3.0, "/speed", [1.0, 2.0]))


def test_what_f_gets():
    class All(Motion):
        size = Vector(2, start=(1, 2))
        off = Vector(1)

        @staticmethod
        def f(x, dt, size, off, setting=(1, 2)):
            seen.append((size, off, setting))
            return x

    seen = []
    motion = All(setting=[3, 4])
    x = robot(motion).estimator(Start()).x
    assert list(x.layout)[-2:] == ["angular_velocity_b", "size"]
    ModelStep(motion, 0.1)(x)
    size, off, setting = seen[-1]
    np.testing.assert_array_equal([*size, *off, *setting], [0, 0, 0, 3, 4])


def test_an_imu_and_a_motion_do_not_go_together():
    with pytest.raises(ValueError, match="either an IMU or a motion"):
        Robot(IMU("/imu", at=(0, 0, 0)), motion=Coasting())
    with pytest.raises(ValueError, match="'/u' is used twice"):
        Robot(Wheels("/u", at=(0, 0, 0)), motion=Driven("/u"))
    with pytest.raises(TypeError, match="motion has to be a Motion"):
        Robot(motion=Driven)


def test_mistakes_in_the_class_are_found_at_once():
    def motion(f, **attributes):
        return type("Mine", (Motion,), {"f": staticmethod(f), **attributes})

    with pytest.raises(TypeError, match="an input needs both"):
        motion(lambda x, u, dt: x)
    with pytest.raises(TypeError, match="an input needs both"):
        motion(lambda x, dt: x, dim=2, noise=1)
    with pytest.raises(TypeError, match="what is 'drag'"):
        motion(lambda x, dt, drag: x)
    with pytest.raises(TypeError, match="'drag' is declared but not an argument of f"):
        motion(lambda x, dt: x, drag=Vector(1))
    with pytest.raises(TypeError, match="'noise' already means something else"):
        motion(lambda x, dt, noise=1: x)
    with pytest.raises(TypeError, match="@staticmethod"):
        type("Mine", (Motion,), {"f": lambda self, x, dt: x})

    with pytest.raises(TypeError, match="how large is the noise of u"):
        motion(lambda x, u, dt: x, dim=2)("/u")
    with pytest.raises(TypeError, match="needs the topic of its input"):
        Driven()
    with pytest.raises(TypeError, match="has no input u"):
        motion(lambda x, dt: x)("/u")
    with pytest.raises(TypeError, match="has no option 'dragg'"):
        Boat("/u", dragg=1)
    with pytest.raises(TypeError, match="has no formula"):
        Motion()
    wrong = motion(lambda x, dt: x.velocity_b())()
    with pytest.raises(TypeError, match="f has to return a state"):
        ModelStep(wrong, 0.1)(some_state(wrong))


def test_changed_settings_are_noticed():
    class Drag(Motion):
        @staticmethod
        def f(x, dt, drag=0.5):
            return x.accelerated(x.angular_velocity_b, -drag * x.velocity_b(), dt)

    motion = Drag()
    x = some_state(motion)
    before = ModelStep(motion, 0.1).jacobian(x)
    motion.drag = 1.0
    after = ModelStep(motion, 0.1).jacobian(x)
    np.testing.assert_allclose(before[3:6, 3:6], 0.95 * np.eye(3), atol=1e-12)
    np.testing.assert_allclose(after[3:6, 3:6], 0.9 * np.eye(3), atol=1e-12)


def test_state_keeps_what_is_known():
    x = some_state(Boat("/u"))
    y = x.driven((0, 0, 1), (1, 0, 0), 0.1)
    assert isinstance(y, State) and y.layout is x.layout and y.origin_b is x.origin_b
    np.testing.assert_array_equal(y["drag"], x["drag"])
