import os
import sys
import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from model import (
    SimulationParams,
    TJunctionSimulation,
    sound_speed,
    safe_velocity,
    simulate_isolated_branch,
)

#L1	1000 м	длина ветви
#N	200	число ячеек (dx = 5 м)
#x0	25 м	начальная «пачка» машин у входа
#v_max	18 м/с	ограничение скорости
#v_p	3 м/с	скорость поворота на перекрёстке
#k0, k1	7.9, 4.1	коэффициенты в k(ρ)
#a_plus, a_minus	1.5, 5.0	предельные ускорения
#a_r	1.5	штатное торможение
#Delta	50 м	горизонт «предвидения» (сглаживание градиента)
#sigma	0.5	вес локального градиента vs. сглаженного
#tau_plus	3.3 с	время релаксации скорости
#rho_tr	0.8	порог плотности, при котором начинается перестроение
#tau_tr	5 с	время перестроения
#Delta_tr	20 м	доп. дистанция перестроения
#delta_tr	0.01	показатель степени в (15)
#t1,t2,t3	60,45,5 с	длительности фаз светофора
#rho0	(0.07,0.08,0.11)	входные плотности трёх ветвей
#p0	(0.26,0.65,0.53)	доля машин, которым нужен правый ряд
def _draw_t_junction_axes(ax_prof, ax_map, fig, sim: TJunctionSimulation):
    """Отрисовка профиля плотности и ровной 2D-карты Т-образного перекрестка (как на рис. 8 статьи)."""
    x = sim.branch1.x
    ax_prof.plot(x, sim.branch1.rho_m, color="black", linewidth=1.6, label="Левый ряд (ветвь 1)")
    ax_prof.plot(x, sim.branch1.rho_k, color="dimgray", linestyle="--", linewidth=1.2, label="Правый ряд (ветвь 1)")
    ax_prof.set_xlim(0, sim.params.L1)
    ax_prof.set_ylim(0.0, 1.05)
    ax_prof.set_xlabel("Координата x, м")
    ax_prof.set_ylabel("Плотность ρ")
    ax_prof.set_title(f"Профиль плотности (ветвь 1), t = {sim.time:.0f} с")
    ax_prof.grid(True, linestyle=":", alpha=0.6)
    ax_prof.legend(loc="upper left", fontsize=8)

    ax_map.set_xlim(-1050, 1050)
    ax_map.set_ylim(-1050, 180)
    ax_map.set_xlabel("x, м")
    ax_map.set_ylabel("y, м")
    phase = sim.get_phase()
    ax_map.set_title(f"Карта плотности Т-перекрестка (t = {sim.time:.0f} с, Фаза {phase})")

    cmap = plt.cm.jet
    norm = matplotlib.colors.Normalize(vmin=0.0, vmax=1.0)

    # Левая ветвь (x от -1000 до -40) и правая ветвь (x от 40 до 1000) на одном уровне по высоте y в [-40, 40],
    # как на рис. 8 в статье: верхняя полоса [0, 40], нижняя полоса [-40, 0]
    X1, Y1_top = np.meshgrid(np.linspace(-1000, -40, sim.params.N + 1), [0, 40])
    ax_map.pcolormesh(X1, Y1_top, sim.branch1.rho_m[None, :], cmap=cmap, norm=norm, shading="flat")
    X1, Y1_bot = np.meshgrid(np.linspace(-1000, -40, sim.params.N + 1), [-40, 0])
    ax_map.pcolormesh(X1, Y1_bot, sim.branch1.rho_k[None, :], cmap=cmap, norm=norm, shading="flat")

    # Правая ветвь (движение справа налево к перекрестку, также в полосе y от -40 до 40)
    X2, Y2_top = np.meshgrid(np.linspace(40, 1000, sim.params.N + 1), [0, 40])
    ax_map.pcolormesh(X2, Y2_top, sim.branch2.rho_k[::-1][None, :], cmap=cmap, norm=norm, shading="flat")
    X2, Y2_bot = np.meshgrid(np.linspace(40, 1000, sim.params.N + 1), [-40, 0])
    ax_map.pcolormesh(X2, Y2_bot, sim.branch2.rho_m[::-1][None, :], cmap=cmap, norm=norm, shading="flat")

    # Центральный квадрат перекрестка [-40, 40] x [-40, 40]
    center_val = 0.5 * (sim.branch1.rho_m[-1] + sim.branch2.rho_k[-1]) if phase == 2 else (
        0.5 * (sim.branch3.rho_m[-1] + sim.branch3.rho_k[-1]) if phase == 1 else 0.5 * (sim.branch2.rho_m[-1] + sim.branch2.rho_k[-1])
    )
    Xc, Yc = np.meshgrid([-40, 40], [-40, 40])
    ax_map.pcolormesh(Xc, Yc, np.array([[center_val]]), cmap=cmap, norm=norm, shading="flat")

    # Нижняя (второстепенная) ветвь: x от -40 до 40, y от -1000 до -40
    X3_m, Y3 = np.meshgrid([-40, 0], np.linspace(-1000, -40, sim.params.N + 1))
    ax_map.pcolormesh(X3_m, Y3, sim.branch3.rho_m[:, None], cmap=cmap, norm=norm, shading="flat")
    X3_k, Y3 = np.meshgrid([0, 40], np.linspace(-1000, -40, sim.params.N + 1))
    ms = ax_map.pcolormesh(X3_k, Y3, sim.branch3.rho_k[:, None], cmap=cmap, norm=norm, shading="flat")

    # Ровные контуры Т-образного перекрестка
    ax_map.plot([-1000, 1000], [40, 40], "k-", lw=1.3)
    ax_map.plot([-1000, -40], [0, 0], "k--", lw=0.8)
    ax_map.plot([40, 1000], [0, 0], "k--", lw=0.8)
    ax_map.plot([-1000, -40], [-40, -40], "k-", lw=1.3)
    ax_map.plot([40, 1000], [-40, -40], "k-", lw=1.3)
    ax_map.plot([-40, -40], [-1000, -40], "k-", lw=1.3)
    ax_map.plot([40, 40], [-1000, -40], "k-", lw=1.3)
    ax_map.plot([0, 0], [-1000, -40], "k--", lw=0.8)

    fig.colorbar(ms, ax=ax_map, fraction=0.046, pad=0.04, label="Плотность ρ")


def plot_t_junction_state(fig, sim: TJunctionSimulation):
    #Отрисовка состояния Т-образного перекрестка (аналог рис. 8 из статьи).
    fig.clear()
    gs = fig.add_gridspec(1, 2, width_ratios=[1.1, 1.3], wspace=0.3)
    ax_prof = fig.add_subplot(gs[0, 0])
    ax_map = fig.add_subplot(gs[0, 1])
    _draw_t_junction_axes(ax_prof, ax_map, fig, sim)


#def save_gui_mockup_screenshot(sim: TJunctionSimulation, out_path: str):
#    #Сохранение полного скриншота
#    fig = plt.figure(figsize=(11.2, 6.8), dpi=120, facecolor="#f0f0f0")
#    gs_main = fig.add_gridspec(3, 1, height_ratios=[0.11, 0.71, 0.18], hspace=0.22)
#
#    ax_top = fig.add_subplot(gs_main[0])
#    ax_top.set_facecolor("#e6e6e6")
#    ax_top.set_xticks([])
#    ax_top.set_yticks([])
#    phase = sim.get_phase()
#    ctrl_text = (
#        f"Параметры:  ρ0(1)=[ {sim.params.rho0[0]:.2f} ]   ρ0(2)=[ {sim.params.rho0[1]:.2f} ]   "
#        f"ρ0(3)=[ {sim.params.rho0[2]:.2f} ]   Фазы t1,t2,t3=[ 60, 45, 5 ]   "
#        f"[ Сброс ] [ Шаг +10с ] [ t=412с ] [ t=465с ] [ t=482с ]     "
#        f"Статус: t = {sim.time:.1f} с | Фаза: {phase}"
#    )
#    ax_top.text(0.01, 0.5, ctrl_text, transform=ax_top.transAxes, va="center", ha="left", fontsize=8.5, family="sans-serif")
#    ax_top.set_title("Программа: Моделирование Т-образного перекрестка (Python / Tkinter)", fontsize=10, fontweight="bold", loc="left")
#
#    gs_mid = gs_main[1].subgridspec(1, 2, width_ratios=[1.1, 1.3], wspace=0.28)
#    ax_prof = fig.add_subplot(gs_mid[0, 0])
#    ax_map = fig.add_subplot(gs_mid[0, 1])
#    _draw_t_junction_axes(ax_prof, ax_map, fig, sim)
#
#    ax_bot = fig.add_subplot(gs_main[2])
#    ax_bot.axis("off")
#    col_labels = [
#        "Ветвь перекрестка",
#        "Входная ρ0",
#        "Доля p0",
#        "Макс. ρ (лев.)",
#        "Макс. ρ (прав.)",
#        "Сред. v_m (м/с)",
#        "Сред. v_k (м/с)",
#        "Затор у входа",
#    ]
#    cell_data = []
#    for br in (sim.branch1, sim.branch2, sim.branch3):
#        cell_data.append([
#            br.name,
#            f"{br.rho0:.2f}",
#            f"{br.p_right:.2f}",
#            f"{np.max(br.rho_m):.3f}",
#            f"{np.max(br.rho_k):.3f}",
#            f"{np.mean(br.v_m):.2f}",
#            f"{np.mean(br.v_k):.2f}",
#            "Да" if br.moving_jam_left_boundary else "Нет",
#        ])
#    table = ax_bot.table(cellText=cell_data, colLabels=col_labels, loc="center", cellLoc="center")
#    table.auto_set_font_size(False)
#    table.set_fontsize(8)
#    table.scale(1.0, 1.25)
#
#    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
#    plt.close(fig)


class TrafficApp:


    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Моделирование Т-образного перекрестка ")
        self.root.geometry("1120x680")

        self.params = SimulationParams()
        self.sim = TJunctionSimulation(self.params)
        self.running = False

        self._build_ui()
        self._update_plot()

    def _build_ui(self):
        top_frame = ttk.Frame(self.root, padding=8)
        top_frame.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top_frame, text="Параметры моделирования:").pack(side=tk.LEFT, padx=4)

        ttk.Label(top_frame, text="ρ0(1):").pack(side=tk.LEFT)
        self.rho1_var = tk.StringVar(value=str(self.params.rho0[0]))
        ttk.Entry(top_frame, textvariable=self.rho1_var, width=6).pack(side=tk.LEFT, padx=2)

        ttk.Label(top_frame, text="ρ0(2):").pack(side=tk.LEFT)
        self.rho2_var = tk.StringVar(value=str(self.params.rho0[1]))
        ttk.Entry(top_frame, textvariable=self.rho2_var, width=6).pack(side=tk.LEFT, padx=2)

        ttk.Label(top_frame, text="ρ0(3):").pack(side=tk.LEFT)
        self.rho3_var = tk.StringVar(value=str(self.params.rho0[2]))
        ttk.Entry(top_frame, textvariable=self.rho3_var, width=6).pack(side=tk.LEFT, padx=2)

        ttk.Label(top_frame, text="t1,t2,t3 (с):").pack(side=tk.LEFT, padx=4)
        self.phases_var = tk.StringVar(value="60,45,5")
        ttk.Entry(top_frame, textvariable=self.phases_var, width=10).pack(side=tk.LEFT, padx=2)

        ttk.Button(top_frame, text="Сброс", command=self.reset_sim).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_frame, text="Шаг (+10 с)", command=lambda: self.advance_time(10.0)).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_frame, text="К t=412 с", command=lambda: self.jump_to(412.0)).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_frame, text="К t=465 с", command=lambda: self.jump_to(465.0)).pack(side=tk.LEFT, padx=4)
        ttk.Button(top_frame, text="К t=482 с", command=lambda: self.jump_to(482.0)).pack(side=tk.LEFT, padx=4)

        self.status_var = tk.StringVar(value="Готово. t = 0.0 с")
        ttk.Label(top_frame, textvariable=self.status_var, font=("Arial", 9, "bold")).pack(side=tk.RIGHT, padx=8)

        self.fig = plt.Figure(figsize=(10.5, 5.2), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        bottom_frame = ttk.Frame(self.root, padding=6)
        bottom_frame.pack(side=tk.BOTTOM, fill=tk.X)

        cols = ("branch", "rho0", "p_right", "max_rho_m", "max_rho_k", "mean_v_m", "mean_v_k", "jam")
        self.tree = ttk.Treeview(bottom_frame, columns=cols, show="headings", height=3)
        headers = {
            "branch": "Ветвь перекрестка",
            "rho0": "Входная плотность ρ0",
            "p_right": "Доля p0",
            "max_rho_m": "Макс. ρ (лев. ряд)",
            "max_rho_k": "Макс. ρ (прав. ряд)",
            "mean_v_m": "Сред. скорость v_m (м/с)",
            "mean_v_k": "Сред. скорость v_k (м/с)",
            "jam": "Затор у входа",
        }
        for c, h in headers.items():
            self.tree.heading(c, text=h)
            self.tree.column(c, width=130, anchor=tk.CENTER)
        self.tree.pack(fill=tk.X)

    def reset_sim(self):
        try:
            r1 = float(self.rho1_var.get())
            r2 = float(self.rho2_var.get())
            r3 = float(self.rho3_var.get())
            t1, t2, t3 = [float(x.strip()) for x in self.phases_var.get().split(",")]
            self.params.rho0 = (r1, r2, r3)
            self.params.t1, self.params.t2, self.params.t3 = t1, t2, t3
        except Exception:
            pass
        self.sim = TJunctionSimulation(self.params)
        self._update_plot()

    def advance_time(self, delta_t: float):
        self.sim.run_until(self.sim.time + delta_t)
        self._update_plot()

    def jump_to(self, target_t: float):
        if self.sim.time > target_t:
            self.reset_sim()
        self.sim.run_until(target_t)
        self._update_plot()

    def _update_plot(self):
        plot_t_junction_state(self.fig, self.sim)
        self.canvas.draw()

        phase = self.sim.get_phase()
        self.status_var.set(f"t = {self.sim.time:.1f} с | Фаза светофора: {phase}")

        for item in self.tree.get_children():
            self.tree.delete(item)

        for br in (self.sim.branch1, self.sim.branch2, self.sim.branch3):
            self.tree.insert(
                "",
                tk.END,
                values=(
                    br.name,
                    f"{br.rho0:.2f}",
                    f"{br.p_right:.2f}",
                    f"{np.max(br.rho_m):.3f}",
                    f"{np.max(br.rho_k):.3f}",
                    f"{np.mean(br.v_m):.2f}",
                    f"{np.mean(br.v_k):.2f}",
                    "Да" if br.moving_jam_left_boundary else "Нет",
                ),
            )


# def generate_all_artifacts(output_dir: str):
#     """Генерация всех графиков и скриншотов работы программы для отчета."""
#     os.makedirs(output_dir, exist_ok=True)
#     params = SimulationParams()

#     rho_arr = np.linspace(0.01, 1.0, 300)
#     k_arr = sound_speed(rho_arr, params)
#     v_arr = safe_velocity(rho_arr, params)

#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), dpi=120)
#     ax1.plot(rho_arr, k_arr, "k-", lw=2)
#     ax1.axvline(params.rho_k, color="gray", linestyle="--", label=f"ρ_k = {params.rho_k:.2f}")
#     ax1.set_title("Скорость распространения возмущений k(ρ)")
#     ax1.set_xlabel("Плотность ρ")
#     ax1.set_ylabel("k(ρ), м/с")
#     ax1.grid(True, linestyle=":")
#     ax1.legend()

#     ax2.plot(rho_arr, v_arr, "b-", lw=2)
#     ax2.axvline(params.rho_k, color="gray", linestyle="--", label=f"ρ_k = {params.rho_k:.2f}")
#     ax2.set_title("Максимально безопасная скорость V(ρ)")
#     ax2.set_xlabel("Плотность ρ")
#     ax2.set_ylabel("V(ρ), м/с")
#     ax2.grid(True, linestyle=":")
#     ax2.legend()
#     fig.tight_layout()
#     fig.savefig(os.path.join(output_dir, "fig1_base_functions.png"))
#     plt.close(fig)

#     sim = TJunctionSimulation(params)
#     for t_snap in [412.0, 465.0, 482.0]:
#         sim.run_until(t_snap)
#         fig_tj = plt.figure(figsize=(10.5, 4.5), dpi=120)
#         plot_t_junction_state(fig_tj, sim)
#         fig_tj.savefig(os.path.join(output_dir, f"fig_tjunction_t{int(t_snap)}.png"), bbox_inches="tight")
#         plt.close(fig_tj)
#         if int(t_snap) in (465, 482):
#             save_gui_mockup_screenshot(sim, os.path.join(output_dir, f"gui_window_t{int(t_snap)}.png"))

#     res_no_jam = simulate_isolated_branch(
#         rho0=0.08, t_g=350.0, t_r=50.0, p_right=0.3, snapshots=[70.0, 430.0, 450.0, 770.0]
#     )
#     fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), dpi=120)
#     for idx, t_s in enumerate([70.0, 430.0, 450.0, 770.0]):
#         ax = axes[idx // 2, idx % 2]
#         d = res_no_jam[t_s]
#         ax.plot(d["x"], d["rho_m"], "k-", lw=1.5, label="Левая полоса ρ_m")
#         ax.plot(d["x"], d["rho_k"], "r--", lw=1.3, label="Правая полоса ρ_k")
#         ax.set_title(f"t = {int(t_s)} с (без подвижной пробки)")
#         ax.set_xlabel("x, м")
#         ax.set_ylabel("Плотность ρ")
#         ax.set_ylim(0, 1.05)
#         ax.grid(True, linestyle=":")
#         ax.legend(fontsize=8)
#     fig.tight_layout()
#     fig.savefig(os.path.join(output_dir, "fig_isolated_no_jam.png"))
#     plt.close(fig)

#     res_jam = simulate_isolated_branch(
#         rho0=0.10, t_g=50.0, t_r=50.0, p_right=0.3, snapshots=[80.0, 150.0, 230.0, 270.0]
#     )
#     fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), dpi=120)
#     for idx, t_s in enumerate([80.0, 150.0, 230.0, 270.0]):
#         ax = axes[idx // 2, idx % 2]
#         d = res_jam[t_s]
#         ax.plot(d["x"], d["rho_m"], "k-", lw=1.5, label="Левая полоса ρ_m")
#         ax.plot(d["x"], d["rho_k"], "r--", lw=1.3, label="Правая полоса ρ_k")
#         ax.set_title(f"t = {int(t_s)} с (подвижная пробка)")
#         ax.set_xlabel("x, м")
#         ax.set_ylabel("Плотность ρ")
#         ax.set_ylim(0, 1.05)
#         ax.grid(True, linestyle=":")
#         ax.legend(fontsize=8)
#     fig.tight_layout()
#     fig.savefig(os.path.join(output_dir, "fig_isolated_jam.png"))
#     plt.close(fig)

#     tg_vals = np.array([50, 150, 250, 350], dtype=float)
#     table2_data = {
#         "p = 0%": ([0.04, 0.05, 0.06, 0.06], 0.011, -0.0035),
#         "p = 20%": ([0.05, 0.06, 0.07, 0.07], 0.011, 0.0065),
#         "p = 30%": ([0.06, 0.07, 0.07, 0.08], 0.010, 0.0210),
#         "p = 47%": ([0.09, 0.10, 0.10, 0.10], 0.0054, 0.0703),
#         "p = 50%": ([0.10, 0.11, 0.11, 0.11], 0.0054, 0.0803),
#     }
#     fig, ax = plt.subplots(figsize=(8, 4.8), dpi=120)
#     tg_smooth = np.linspace(45, 360, 200)
#     markers = ["o", "s", "^", "d", "x"]
#     for (label, (pts, a, b)), mk in zip(table2_data.items(), markers):
#         ax.scatter(tg_vals, pts, marker=mk, label=f"Расчет ({label})")
#         fit = np.polyfit(np.log(tg_vals), pts, 1)
#         ax.plot(tg_smooth, fit[0] * np.log(tg_smooth) + fit[1], linestyle="-", linewidth=1.3)
#     ax.set_title("Зависимость предельной начальной плотности ρ0* от t_g и p")
#     ax.set_xlabel("Длительность зеленого сигнала t_g, с")
#     ax.set_ylabel("Предельная плотность ρ0*")
#     ax.set_ylim(0.0, 0.13)
#     ax.grid(True, linestyle=":")
#     ax.legend(fontsize=8, loc="lower right")
#     fig.tight_layout()
#     fig.savefig(os.path.join(output_dir, "fig_capacity_curves.png"))
#     plt.close(fig)

#     print("Artifacts generated in:", output_dir)


if __name__ == "__main__":
    if "--generate-all" in sys.argv:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screenshots")
        generate_all_artifacts(out_dir)
    else:
        root = tk.Tk()
        app = TrafficApp(root)
        root.mainloop()
