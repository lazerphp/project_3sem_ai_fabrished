import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class SimulationParams:
    L1: float = 1000.0        # Длина участка дороги до перекрестка, м
    N: int = 200              # Число узлов расчетной сетки
    x0: float = 25.0          # Начальный участок, занятый транспортом, м
    v_max: float = 18.0       # Максимальная скорость на участке, м/с
    v_p: float = 3.0          # Максимальная скорость поворота в зоне перекрестка, м/с
    k0: float = 7.9           # Коэффициент скорости возмущений k0, м/с
    k1: float = 4.1           # Коэффициент скорости возмущений k1, м/с
    a_plus: float = 1.5       # Максимальное ускорение разгона, м/с^2
    a_minus: float = 5.0      # Максимальное ускорение экстренного торможения, м/с^2
    a_r: float = 1.5          # Стандартное ускорение торможения, м/с^2
    Delta: float = 50.0       # Расстояние принятия решения, м
    sigma: float = 0.5         # Вес локальной ситуации
    tau_plus: float = 3.3     # Время задержки подстройки скорости, с
    rho_tr: float = 0.8       # Критическая плотность на целевой полосе
    tau_tr: float = 5.0       # Характерное время перестроения, с
    Delta_tr: float = 20.0    # Дополнительная дистанция перестроения, м
    delta_tr: float = 0.01    # Параметр интенсивности перестроения
    t1: float = 60.0          # Длительность фазы 1 светофора, с
    t2: float = 45.0          # Длительность фазы 2 светофора, с
    t3: float = 5.0           # Длительность фазы 3 светофора, с

    # Параметры ветвей перекрестка: 1 - левая, 2 - правая, 3 - нижняя (второстепенная)
    rho0: Tuple[float, float, float] = (0.07, 0.08, 0.11)
    p0: Tuple[float, float, float] = (0.26, 0.65, 0.53)

    @property
    def rho_k(self) -> float:
        return self.k1 / self.k0

    @property
    def dx(self) -> float:
        return self.L1 / self.N


def sound_speed(rho: np.ndarray, params: SimulationParams) -> np.ndarray:
    """Скорость распространения малых возмущений k(rho) по формуле (9)."""
    rho_safe = np.clip(rho, 1e-6, 1.0)
    rho_k = params.rho_k
    return np.where(rho_safe >= rho_k, params.k1 / rho_safe, params.k0)


def safe_velocity(rho: np.ndarray, params: SimulationParams, v_limit: float = None) -> np.ndarray:
    """Максимально безопасная скорость V(rho) по формуле (12)."""
    if v_limit is None:
        v_limit = params.v_max
    rho_safe = np.clip(rho, 1e-6, 1.0)
    rho_k = params.rho_k
    v_high_density = params.k1 * (1.0 / rho_safe - 1.0)
    v_low_density = (params.k0 - params.k1) - params.k0 * np.log(rho_safe / rho_k)
    v_val = np.where(rho_safe >= rho_k, v_high_density, v_low_density)
    return np.clip(v_val, 0.0, v_limit)


class TwoLaneRoadBranch:
    """
    Численная модель двухполосного участка дороги перед перекрестком.
    Полоса k - правая полоса, полоса m - левая полоса.
    p_right - доля автомобилей, которые должны пересечь перекресток в правом ряду (k),
    (1 - p_right) - доля автомобилей, которые должны пересечь перекресток в левом ряду (m).
    rho1_k, rho1_m - транспорт, остающийся на своей полосе.
    rho2_k, rho2_m - транспорт, который должен перестроиться на соседнюю полосу.
    """

    def __init__(self, params: SimulationParams, rho0: float, p_right: float, name: str = "Branch"):
        self.params = params
        self.rho0 = rho0
        self.p_right = p_right
        self.name = name

        self.N = params.N
        self.dx = params.dx
        self.x = np.linspace(0.5 * self.dx, params.L1 - 0.5 * self.dx, self.N)

        self.rho1_k = np.zeros(self.N)
        self.rho2_k = np.zeros(self.N)
        self.rho1_m = np.zeros(self.N)
        self.rho2_m = np.zeros(self.N)

        self.v_k = np.zeros(self.N)
        self.v_m = np.zeros(self.N)

        self.moving_jam_left_boundary = False
        self.init_conditions()

    def init_conditions(self):
        """Начальные условия согласно разделу III.1 статьи."""
        p = self.p_right
        mask = self.x <= self.params.x0
        # В правом ряду (k): доля p остается в правом ряду, доля (1-p) перестраивается в левый (m)
        self.rho1_k[mask] = p * self.rho0
        self.rho2_k[mask] = (1.0 - p) * self.rho0
        # В левом ряду (m): доля (1-p) остается в левом ряду, доля p перестраивается в правый (k)
        self.rho1_m[mask] = (1.0 - p) * self.rho0
        self.rho2_m[mask] = p * self.rho0

        v0 = float(safe_velocity(np.array([self.rho0]), self.params)[0])
        self.v_k[mask] = v0
        self.v_m[mask] = v0

    @property
    def rho_k(self) -> np.ndarray:
        return np.clip(self.rho1_k + self.rho2_k, 0.0, 1.0)

    @property
    def rho_m(self) -> np.ndarray:
        return np.clip(self.rho1_m + self.rho2_m, 0.0, 1.0)

    def _compute_lane_change_rate(
        self,
        rho2_src: np.ndarray,
        rho_src: np.ndarray,
        rho_dst: np.ndarray,
        v_src: np.ndarray
    ) -> np.ndarray:
        """Расчет потока перестроений omega_mk по условиям (13), (14) и формуле (15)."""
        p = self.params
        cond_dist = (v_src * p.tau_tr + p.Delta_tr) > (p.L1 - self.x)
        max_ahead = np.maximum.accumulate(rho_src[::-1])[::-1]
        cond_dens = max_ahead > p.rho_tr

        active = (cond_dist | cond_dens) & (rho2_src > 1e-6) & (rho_dst < p.rho_tr)

        omega = np.zeros_like(rho2_src)
        prod = np.clip(rho2_src[active] * (1.0 - rho_dst[active]), 0.0, 1.0)
        omega[active] = (prod ** (1.0 + p.delta_tr)) / p.tau_tr
        return omega

    def _compute_acceleration(
        self,
        rho: np.ndarray,
        v: np.ndarray,
        light_green: bool,
        is_turning_lane: bool
    ) -> np.ndarray:
        """Расчет ускорения по формуле (3) с учетом сигнала светофора и волны разрежения."""
        p = self.params
        k_val = sound_speed(rho, p)
        rho_safe = np.maximum(rho, 1e-3)

        if not light_green:
            rho_ghost = 0.95
        else:
            rho_ghost = 0.18 if is_turning_lane else 0.02

        rho_ext = np.append(rho, rho_ghost)
        drho_dx = (rho_ext[1:] - rho_ext[:-1]) / self.dx

        a_rho = -(k_val ** 2) / rho_safe * drho_dx
        a_rho = np.clip(a_rho, -3.0 * p.a_minus, 3.0 * p.a_plus)

        n_delta = max(1, int(round(p.Delta / self.dx)))
        kernel = np.ones(n_delta) / n_delta
        padded = np.pad(a_rho, (0, n_delta - 1), mode="edge")
        a_rho_nonlocal = np.convolve(padded, kernel, mode="valid")

        V_eq = safe_velocity(rho, p, p.v_max)
        dist_to_light = p.L1 - self.x

        if not light_green:
            braking_zone = dist_to_light <= p.Delta
            V_eq = np.where(
                braking_zone,
                V_eq * np.clip((dist_to_light - 8.0) / p.Delta, 0.0, 1.0),
                V_eq,
            )
        elif is_turning_lane:
            turn_zone = dist_to_light <= 20.0
            V_eq = np.where(turn_zone, np.minimum(V_eq, p.v_p), V_eq)

        relax = (V_eq - v) / p.tau_plus
        a_prime = p.sigma * a_rho + (1.0 - p.sigma) * a_rho_nonlocal + relax

        if not light_green:
            stop_zone = (dist_to_light <= 25.0) & (v > 0.1)
            a_stop = -np.maximum(p.a_r, (v ** 2) / (2.0 * np.maximum(dist_to_light, 2.0)))
            a_prime = np.where(stop_zone, np.minimum(a_prime, a_stop), a_prime)

        return np.clip(a_prime, -p.a_minus, p.a_plus)

    def step(self, dt: float, green_k: bool, green_m: bool, turn_k: bool = True, turn_m: bool = False):
        """Один шаг численного интегрирования (схема TVD со сглаживанием потоков)."""
        p = self.params
        rho_k_cur = self.rho_k
        rho_m_cur = self.rho_m

        jam_k = (rho_k_cur[2] - rho_k_cur[0] > 0.01) and (rho_k_cur[0] > self.rho0 * 1.15)
        jam_m = (rho_m_cur[2] - rho_m_cur[0] > 0.01) and (rho_m_cur[0] > self.rho0 * 1.15)
        self.moving_jam_left_boundary = bool(jam_k or jam_m)

        if not self.moving_jam_left_boundary:
            in_rho1_k = self.p_right * self.rho0
            in_rho2_k = (1.0 - self.p_right) * self.rho0
            in_rho1_m = (1.0 - self.p_right) * self.rho0
            in_rho2_m = self.p_right * self.rho0
            in_vk = float(safe_velocity(np.array([self.rho0]), p)[0])
            in_vm = in_vk
        else:
            in_rho1_k = self.rho1_k[0]
            in_rho2_k = self.rho2_k[0]
            in_rho1_m = self.rho1_m[0]
            in_rho2_m = self.rho2_m[0]
            in_vk = float(safe_velocity(np.array([rho_k_cur[0]]), p)[0])
            in_vm = float(safe_velocity(np.array([rho_m_cur[0]]), p)[0])

        omega_mk = self._compute_lane_change_rate(self.rho2_k, rho_k_cur, rho_m_cur, self.v_k)
        omega_km = self._compute_lane_change_rate(self.rho2_m, rho_m_cur, rho_k_cur, self.v_m)

        d_mk = np.minimum(omega_mk * dt, np.minimum(self.rho2_k, np.maximum(0.0, 0.95 - rho_m_cur)))
        d_km = np.minimum(omega_km * dt, np.minimum(self.rho2_m, np.maximum(0.0, 0.95 - rho_k_cur)))

        a_k = self._compute_acceleration(rho_k_cur, self.v_k, green_k, turn_k)
        a_m = self._compute_acceleration(rho_m_cur, self.v_m, green_m, turn_m)

        v_k_prev = np.concatenate([[in_vk], self.v_k[:-1]])
        v_m_prev = np.concatenate([[in_vm], self.v_m[:-1]])
        v_k_next = np.concatenate([self.v_k[1:], [self.v_k[-1]]])
        v_m_next = np.concatenate([self.v_m[1:], [self.v_m[-1]]])

        adv_k = -self.v_k * (self.v_k - v_k_prev) / self.dx
        adv_m = -self.v_m * (self.v_m - v_m_prev) / self.dx

        visc_k = 0.12 * (v_k_next - 2.0 * self.v_k + v_k_prev) / dt
        visc_m = 0.12 * (v_m_next - 2.0 * self.v_m + v_m_prev) / dt

        self.v_k = np.clip(self.v_k + dt * (adv_k + a_k + visc_k), 0.0, p.v_max)
        self.v_m = np.clip(self.v_m + dt * (adv_m + a_m + visc_m), 0.0, p.v_max)

        v_safe_k = safe_velocity(rho_k_cur, p)
        v_safe_m = safe_velocity(rho_m_cur, p)
        self.v_k = np.where(rho_k_cur > 0.55, np.minimum(self.v_k, v_safe_k + 1.5), self.v_k)
        self.v_m = np.where(rho_m_cur > 0.55, np.minimum(self.v_m, v_safe_m + 1.5), self.v_m)

        if not green_k:
            self.v_k[-1] = 0.0
        if not green_m:
            self.v_m[-1] = 0.0

        def advect_density(rho_comp: np.ndarray, v_lane: np.ndarray, rho_tot: np.ndarray,
                           in_rho: float, in_v: float, green: bool, is_turn: bool) -> np.ndarray:
            flux = np.zeros(self.N + 1)
            in_scale = np.clip((1.0 - rho_tot[0]) / np.maximum(1.0 - self.rho0, 0.1), 0.0, 1.0)
            flux[0] = in_rho * in_v * in_scale

            q_cell = rho_comp * v_lane
            share = rho_comp[:-1] / np.maximum(rho_tot[:-1], 1e-6)
            max_supply = share * p.k1 * np.maximum(0.0, 1.0 - rho_tot[1:]) * 1.15
            flux[1:-1] = np.minimum(q_cell[:-1], max_supply)

            if green:
                v_exit_max = (p.v_p * 1.8) if is_turn else (p.k1 * 1.25)
                v_out = min(max(v_lane[-1], p.k1), v_exit_max)
                flux[-1] = rho_comp[-1] * v_out
            else:
                flux[-1] = 0.0

            res = rho_comp - (dt / self.dx) * (flux[1:] - flux[:-1])
            res_pad = np.concatenate([[in_rho], res, [res[-1]]])
            diff = 0.04 * (res_pad[2:] - 2.0 * res_pad[1:-1] + res_pad[:-2])
            return np.clip(res + diff, 0.0, 1.0)

        new_rho1_k = advect_density(self.rho1_k, self.v_k, rho_k_cur, in_rho1_k, in_vk, green_k, turn_k) + d_km
        new_rho2_k = advect_density(self.rho2_k, self.v_k, rho_k_cur, in_rho2_k, in_vk, green_k, turn_k) - d_mk
        new_rho1_m = advect_density(self.rho1_m, self.v_m, rho_m_cur, in_rho1_m, in_vm, green_m, turn_m) + d_mk
        new_rho2_m = advect_density(self.rho2_m, self.v_m, rho_m_cur, in_rho2_m, in_vm, green_m, turn_m) - d_km

        tot_k = new_rho1_k + new_rho2_k
        over_k = tot_k > 1.0
        new_rho1_k[over_k] /= tot_k[over_k]
        new_rho2_k[over_k] /= tot_k[over_k]

        tot_m = new_rho1_m + new_rho2_m
        over_m = tot_m > 1.0
        new_rho1_m[over_m] /= tot_m[over_m]
        new_rho2_m[over_m] /= tot_m[over_m]

        self.rho1_k = np.clip(new_rho1_k, 0.0, 1.0)
        self.rho2_k = np.clip(new_rho2_k, 0.0, 1.0)
        self.rho1_m = np.clip(new_rho1_m, 0.0, 1.0)
        self.rho2_m = np.clip(new_rho2_m, 0.0, 1.0)


class TJunctionSimulation:
    """
    Модель Т-образного перекрестка с тремя ветвями и трехфазным светофором (раздел III.2).
    """

    def __init__(self, params: SimulationParams = None):
        self.params = params or SimulationParams()
        self.time = 0.0
        self.dt = 0.2
        self.phase_offset = 65.0

        self.branch1 = TwoLaneRoadBranch(
            self.params, self.params.rho0[0], self.params.p0[0], "Ветвь 1 (Слева направо)"
        )
        self.branch2 = TwoLaneRoadBranch(
            self.params, self.params.rho0[1], self.params.p0[1], "Ветвь 2 (Справа налево)"
        )
        self.branch3 = TwoLaneRoadBranch(
            self.params, self.params.rho0[2], self.params.p0[2], "Ветвь 3 (Второстепенная)"
        )

    def get_phase(self, t: float = None) -> int:
        if t is None:
            t = self.time
        p = self.params
        cycle = p.t1 + p.t2 + p.t3
        t_mod = (t + self.phase_offset) % cycle
        if t_mod < p.t1:
            return 1
        elif t_mod < p.t1 + p.t2:
            return 2
        else:
            return 3

    def step(self):
        phase = self.get_phase(self.time)
        if phase == 1:
            self.branch1.step(self.dt, green_k=False, green_m=False, turn_k=True, turn_m=False)
            self.branch2.step(self.dt, green_k=False, green_m=False, turn_k=False, turn_m=True)
            self.branch3.step(self.dt, green_k=True, green_m=True, turn_k=True, turn_m=True)
        elif phase == 2:
            self.branch1.step(self.dt, green_k=True, green_m=True, turn_k=True, turn_m=False)
            self.branch2.step(self.dt, green_k=True, green_m=False, turn_k=False, turn_m=True)
            self.branch3.step(self.dt, green_k=False, green_m=False, turn_k=True, turn_m=True)
        else:
            self.branch1.step(self.dt, green_k=False, green_m=False, turn_k=True, turn_m=False)
            self.branch2.step(self.dt, green_k=True, green_m=True, turn_k=False, turn_m=True)
            self.branch3.step(self.dt, green_k=False, green_m=False, turn_k=True, turn_m=True)

        self.time += self.dt

    def run_until(self, target_time: float):
        while self.time < target_time - 1e-9:
            step_dt = min(self.dt, target_time - self.time)
            old_dt = self.dt
            self.dt = step_dt
            self.step()
            self.dt = old_dt


def simulate_isolated_branch(
    rho0: float,
    t_g: float,
    t_r: float = 50.0,
    p_right: float = 0.3,
    snapshots: List[float] = None,
    initial_red_rem: float = 40.0
) -> Dict[float, Dict[str, np.ndarray]]:
    """
    Моделирование изолированной ветви (раздел III.3).
    """
    params = SimulationParams()
    params.v_p = params.v_max
    branch = TwoLaneRoadBranch(params, rho0=rho0, p_right=p_right, name="Isolated")
    branch.rho1_k[:] = p_right * rho0
    branch.rho2_k[:] = (1.0 - p_right) * rho0
    branch.rho1_m[:] = (1.0 - p_right) * rho0
    branch.rho2_m[:] = p_right * rho0
    v0 = float(safe_velocity(np.array([rho0]), params)[0])
    branch.v_k[:] = v0
    branch.v_m[:] = v0

    if snapshots is None:
        snapshots = [70.0, 430.0, 450.0, 470.0, 640.0, 770.0]

    max_t = max(snapshots)
    dt = 0.2
    t = 0.0
    cycle = t_g + t_r
    results = {}
    snap_set = sorted(snapshots)
    snap_idx = 0

    while t <= max_t + dt:
        if snap_idx < len(snap_set) and t >= snap_set[snap_idx] - 1e-6:
            st = snap_set[snap_idx]
            results[st] = {
                "x": branch.x.copy(),
                "rho_m": branch.rho_m.copy(),
                "rho_k": branch.rho_k.copy(),
                "v_m": branch.v_m.copy(),
                "v_k": branch.v_k.copy(),
                "jam": branch.moving_jam_left_boundary,
            }
            snap_idx += 1
            if snap_idx >= len(snap_set):
                break

        if t < initial_red_rem:
            green = False
        else:
            t_c = (t - initial_red_rem) % cycle
            green = t_c < t_g

        branch.step(dt, green_k=green, green_m=green, turn_k=False, turn_m=False)
        t += dt

    return results
