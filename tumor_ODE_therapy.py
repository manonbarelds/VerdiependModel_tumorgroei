import math
class TherapyModel:
    """
        Klasse voor simulatie van tumor-groei met verschillende ODE-modellen.
        Met toegevoegde log-kill model (ook Skipper-Schabel-Wilcox wet genoemd).
        Dit beschrijft hoe kankercellen reageren op chemotherapie behandeling.

        Ondersteunde modellen:
            - lineaire_model
            - exponentieel_model
            - mendelsohn_model
            - exponentieel_afvlakkend_model
            - logistisch_model
            - montroll_model
            - allee_model
            - lineair_gelimiteerd_model
            - oppervlakte_gelimiteerd_model
            - von_bertalanffy_model
            - gompertz_model

        Integratiemethoden:
            - Euler
            - Heun
            - Runge-Kutta 4 (RK4)
        """

    def __init__(self, volume: float, delta_t: float, n: int, k: float = 0.0, C: float = 0.0):
        """
        Initialiseer het groeimodel met log-kill model

        Parameters:
            volume: Startvolume (V0)
            delta_t: Tijdstap grootte (dt)
            n: Aantal tijdstappen om te simuleren
            k: effectiviteit van chemotherapie
            C: Actieve dosis/concentratie (C) van het medicijn (0 geen chemo 1 wel chemo)
        """
        self.start_volume = volume
        self.delta_t = delta_t
        self.n = n
        self.k = k
        self.C = C

    def _step_euler(self, f, V, t, dt):
        """Euler integratie stap."""
        return V + f(V, t) * dt

    def _step_heun(self, f, V, t, dt):
        """Heun methode (Predictor-Corrector)."""
        k1 = f(V, t)
        k2 = f(V + k1 * dt, t + dt)
        return V + 0.5 * (k1 + k2) * dt

    def _step_rk4(self, f, V, t, dt):
        """
        Runge-Kutta 4e Orde.
        """
        k1 = f(V, t)
        k2 = f(V + 0.5 * k1 * dt, t + 0.5 * dt)
        k3 = f(V + 0.5 * k2 * dt, t + 0.5 * dt)
        k4 = f(V + k3 * dt, t + dt)
        return V + (k1 + 2 * k2 + 2 * k3 + k4) / 6 * dt

    def _simulate(self, f, methode="rk4", C_schema=None):
        """
        Simuleer een ODE-model met de opgegeven integratiemethode, met rk4 als default.

        Parameters:
            f (callable): functie f(V, t) die dV/dt retourneert
            methode (str): 'euler', 'heun', of 'rk4' met rk4 als default
            C_schema: functie die de concentratie C terug geeft in loop van tijd t, met None (geen chemo) als default
            zodat vaste self.C wordt gebruikt.

        Returns:
            Ts (list[float]): tijdstappen
            Vs (list[float]): volumes bij elke tijdstap
        """
        stepper = {
            "euler": self._step_euler,
            "heun": self._step_heun,
            "rk4": self._step_rk4
        }.get(methode.lower(), self._step_rk4)

        Ts = [0]
        Vs = [self.start_volume]
        V = self.start_volume
        t = 0

        for _ in range(self.n):
            # voor elke tussenstap van bijv rk4 wordt de concentratie berekend om te gebruiken in de groei
            def f_totaal(V_moment, t_moment):
                # Bepaal C voor dit specifieke tijdstip t_moment
                C_moment = C_schema(t_moment) if callable(C_schema) else self.C
                return f(V_moment, t_moment) - (self.k * C_moment * V_moment)

            V = stepper(f_totaal, V, t, self.delta_t)
            t += self.delta_t
            Ts.append(t)
            Vs.append(V)

        return Ts, Vs

    def lineaire_model(self, c, methode="rk4", C_schema=None):
        """Dv/Dt = c"""
        return self._simulate(lambda V, t: c, methode, C_schema)


    def exponentieel_model(self, c, methode="rk4", C_schema=None):
        """Dv/Dt = c * V"""
        return self._simulate(lambda V, t: c * V, methode, C_schema)

    def mendelsohn_model(self, c, d, methode="rk4", C_schema=None):
        """Dv/Dt = c * V^d"""
        # Anders math domain error..
        return self._simulate(lambda V, t: c * math.pow(max(1e-6, V), d), methode, C_schema)

    def logistisch_model(self, c, V_max, methode="rk4", C_schema=None):
        """Dv/Dt = c * V * (1 - V/Vmax)"""
        return self._simulate(lambda V, t: c * V * (1 - V / V_max), methode, C_schema)

    def gompertz_model(self, c, V_max, methode="rk4", C_schema=None):
        """Dv/Dt = c * V * ln(Vmax / V)"""
        # Mag geen log(0) zijn...
        func = lambda V, t: c * V * math.log(V_max / V) if V > 1e-9 else 0
        return self._simulate(func, methode, C_schema)

    def von_bertalanffy_model(self, c, d, methode="rk4", C_schema=None):
        """Dv/Dt = c * V^(2/3) - d * V"""
        return self._simulate(lambda V, t: c * math.pow(max(0, V), 2 / 3) - d * V, methode, C_schema)

    def exponentieel_afvlakkend_model(self, c, V_max, methode="rk4", C_schema=None):
        """Dv/Dt = c * (Vmax - V)"""
        return self._simulate(lambda V, t: c * (V_max - V), methode, C_schema)

    def allee_effect_model(self, c, V_min, V_max, methode="rk4", C_schema=None):
        """Dv/Dt = c * (V - Vmin) * (Vmax - V)"""
        return self._simulate(lambda V, t: c * (V - V_min) * (V_max - V), methode, C_schema)

    def lineair_gelimiteerd_model(self, c, d, methode="rk4", C_schema=None):
        """Dv/Dt = c * V / (V + d)"""
        return self._simulate(lambda V, t: c * (V / (V + d)), methode, C_schema)

    def oppervlak_gelimiteerd_model(self, c, d, methode="rk4", C_schema=None):
        """Dv/Dt = c * V / (V + d)^(1/3)"""
        return self._simulate(lambda V, t: c * V / math.pow((V + d), 1 / 3), methode, C_schema)

