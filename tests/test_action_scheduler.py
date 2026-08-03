import numpy as np
import pytest
from NATWORK.scripts.src.Action.action_scheduler import SimpleScheduler

def test_scheduler_init_and_update():
    num_users = 3
    user_rates = np.array([5, 10, 7])
    num_prbs = 6
    snr_prbs = np.random.rand(num_prbs) * 30

    scheduler = SimpleScheduler(num_users, user_rates, num_prbs, snr_prbs)

    # Jamming_mask inicial debe ser todo False
    assert np.all(scheduler.jamming_mask == False)
    assert scheduler.num_users == num_users
    assert scheduler.total_num_prbs == num_prbs

    # update_params con datos correctos
    new_jamming_mask = np.array([False, True, False, False, True, False])
    new_num_users = 2
    new_user_rates = np.array([8, 12])
    new_snr_prbs = np.random.rand(num_prbs) * 30

    scheduler.update_params(new_jamming_mask, new_num_users, new_user_rates, new_snr_prbs)
    assert np.array_equal(scheduler.jamming_mask, new_jamming_mask)
    assert scheduler.num_users == new_num_users
    assert np.array_equal(scheduler.user_rates, new_user_rates)
    assert np.array_equal(scheduler.snr_prbs, new_snr_prbs)

def test_update_params_size_error():
    num_users = 3
    user_rates = np.array([5, 10, 7])
    num_prbs = 4
    snr_prbs = np.random.rand(num_prbs) * 30

    scheduler = SimpleScheduler(num_users, user_rates, num_prbs, snr_prbs)

    # jamming_mask tamaño incorrecto
    with pytest.raises(ValueError):
        scheduler.update_params(np.array([False, True]), num_users, user_rates, snr_prbs)
    # user_rates tamaño incorrecto
    with pytest.raises(ValueError):
        scheduler.update_params(np.zeros(num_prbs, dtype=bool), 2, np.array([5]), snr_prbs)
    # snr_prbs tamaño incorrecto
    with pytest.raises(ValueError):
        scheduler.update_params(np.zeros(num_prbs, dtype=bool), num_users, user_rates, np.array([1,2]))
