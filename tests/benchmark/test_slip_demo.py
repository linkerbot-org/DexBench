import numpy as np

from vtla_bench.benchmark.slip_demo import motion_metrics


def trace(slip=True, lift_object=True, lose_contact=False):
    time = np.arange(0, 6, 1 / 240)
    palm = np.tile([0., 0., 1., 1., 0., 0., 0.], (len(time), 1))
    palm[:, 2] += np.minimum(time, 1.) * .15
    obj = palm.copy()
    obj[:, 0] += .05
    if not lift_object:
        obj[:, 2] = 1.
    if slip:
        obj[:, 2] -= np.clip((time - 1.1) / .4, 0, 1) * .008
    fingers = np.full(len(time), 3)
    if lose_contact:
        fingers[time > 1.35] = 0
    return motion_metrics(time, obj, palm, np.gradient(obj[:, :3], time, axis=0),
                          np.gradient(palm[:, :3], time, axis=0), np.zeros((len(time), 3)),
                          obj[:, 2] < 1.001, fingers)


def test_relative_slip_and_subsequent_hold_are_independent_motion_evidence():
    result = trace()
    assert result["slip_reached"]
    assert result["recovered_hold_reached"]
    assert .007 < result["max_downward_slip_m"] < .009
    assert 1.1 < result["slip_time_s"] < 1.5
    assert result["recovered_hold_end_s"] > 4.4


def test_stable_lift_is_not_slip_recovery():
    result = trace(slip=False)
    assert result["airborne_contact_reached"]
    assert not result["slip_reached"]
    assert not result["recovered_hold_reached"]


def test_empty_hand_lift_and_dropped_object_do_not_pass():
    assert not trace(lift_object=False)["airborne_contact_reached"]
    assert not trace(lose_contact=True)["recovered_hold_reached"]
