import math

class TumorTherapy2Comp:
    """
    Klasse voor simulatie van tumor-groei Gompertz en Mendelsohn model met 2 compartimenten.
    2 compartimenten bestaan uit S en R, sensitive en resistent
    S is gevoelig voor chemo door het log-kill principe.
    """

    def __init__(self, S_start, R_start, delta_t, n, k):
        """
        Parameters:
            S_start  : Startvolume gevoelige cellen
            R_start  : Startvolume resistente cellen
            delta_t  : Tijdstap grootte (dt)
            n        : Aantal tijdstappen
            k        :  effectiviteit van chemotherapie (alleen werkend op S)
        """
        self.S_start = S_start
        self.R_start = R_start
        self.delta_t = delta_t
        self.n = n
        self.k = k


    def _step_rk4SR(self, f_groei, S, R, t, dt, C_schema):
        """Runge-Kutta 4 integratie voor het gekoppelde systeem van S en R."""

        def system(v_S, v_R, t_moment):
            v_tot = v_S + v_R
            # C berekenen per tussenstap voor goede rk4
            C_moment = C_schema(t_moment) if callable(C_schema) else 1.0
            # dS/dt = groei - log-kill
            ds = f_groei(v_S, v_tot) - (self.k * C_moment * v_S)
            # dR/dt = groei
            dr = f_groei(v_R, v_tot)
            return ds, dr

        # RK4 berekeningen voor beide variabelen tegelijk
        ks1_s, ks1_r = system(S, R, t)
        ks2_s, ks2_r = system(S + 0.5 * dt * ks1_s, R + 0.5 * dt * ks1_r, t + 0.5 * dt)
        ks3_s, ks3_r = system(S + 0.5 * dt * ks2_s, R + 0.5 * dt * ks2_r, t + 0.5 * dt)
        ks4_s, ks4_r = system(S + dt * ks3_s, R + dt * ks3_r, t + dt)

        S_new = S + (dt / 6.0) * (ks1_s + 2 * ks2_s + 2 * ks3_s + ks4_s)
        R_new = R + (dt / 6.0) * (ks1_r + 2 * ks2_r + 2 * ks3_r + ks4_r)

        # Zorg dat populatie niet negatief wordt
        return max(1e-9, S_new), max(1e-9, R_new)

    def _simulate(self, f_groei, C_schema=None):
        """
        Simuleer 2 compartimenten model met rk4 als integratiemethode.
        Parameters:
            f_groei  : groei van welke functie je gebruikt
            C_schema  : concentratie schema van chemotherapie (1 wel chemo, 0 geen chemo)

        Returns:
            Ts, Ss, Rs, Vs_tot
        """
        Ts = [0]
        Ss = [self.S_start]
        Rs = [self.R_start]
        Vs_tot = [self.S_start + self.R_start]

        S, R = self.S_start, self.R_start
        t = 0

        for _ in range(self.n):
            S, R = self._step_rk4SR(f_groei, S, R, t, self.delta_t, C_schema)

            t += self.delta_t
            Ts.append(t)
            Ss.append(S)
            Rs.append(R)
            Vs_tot.append(S + R)

        return Ts, Ss, Rs, Vs_tot

    # Modellen omgeschreven voor 2 compartimenten
    def gompertz_model(self, c, V_max, C_schema=None):
        """dV/dt = c * V * ln(V_max / V_tot)"""
        # if v_tot < V_max else 0 zodat log niet negatief wordt
        return self._simulate(lambda v, v_tot: c * v * math.log(V_max / v_tot) if v_tot < V_max else 0, C_schema)

    def mendelsohn_model(self, c, d, C_schema=None):
        # gebruik van d-1 omdat v * v_tot^(d-1) de groei koppelt aan het totaalvolume
        # omdat S en R niet los van elkaar staan
        """dV/dt = c * V * V_tot^(d-1)"""
        return self._simulate(lambda v, v_tot: c * v * math.pow(v_tot, d - 1), C_schema)


