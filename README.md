# Simulación 3D de Crecimiento de Espuma de Poliuretano

Simulador físico-químico 0D y visor web 3D interactivo (Three.js) para el crecimiento de espuma flexible de poliuretano en un reactor discontinuo cúbico abierto de `25 × 25 × 25 cm`.

## Demo pública (GitHub Pages)

- **Visor 3D interactivo:** https://mmontoyadev.github.io/simulacion-pu/
- **Hito congelado `v1.0`:** modelo físico-químico 0D validado (`5/5` tests físicos en `[OK]`) y visor web Three.js verificado (`0` errores en consola/red). Para reproducir exactamente la versión congelada en local:
  ```powershell
  git checkout v1.0
  python -m http.server 8765 --bind 127.0.0.1
  ```
  *(Abrir `http://127.0.0.1:8765/` en el navegador; volver a `main` con `git checkout main`.)*

## Diagnóstico del modelo 0D (`L = 25 cm`)

![Diagnóstico de simulación de espuma de poliuretano L = 25 cm](salida_simulacion/diagnostico_espuma_L25cm.png)

## Archivos principales

- `simulacion_espuma_pu.py`: solver de EDOs (`scipy.integrate.solve_ivp`), validación física y exportación de telemetría.
- `index.html`: aplicación web 3D autocontenida con HUD sincronizado (Realista / Térmica / Corte transversal).
- `salida_simulacion/telemetria_espuma_3d_L25cm.json`: telemetría 3D minificada a 30 fps consumida por `index.html`.
- `salida_simulacion/diagnostico_espuma_L25cm.png`: gráficas de diagnóstico del modelo 0D.
- `requirements.txt`: dependencias de Python del solver.
- `LICENSE`: licencia MIT.

## Comandos operativos

### 1. Instalar dependencias y ejecutar el solver

Requiere Python 3.12+:

```powershell
pip install -r requirements.txt
python simulacion_espuma_pu.py --arista 25 --no-plot
```

Genera `telemetria_espuma_3d_L25cm.json`, `resultados_espuma_L25cm.csv` y `diagnostico_espuma_L25cm.png` dentro de `salida_simulacion/`, y ejecuta los 5 tests de validación física.

### 2. Levantar el servidor HTTP local

Sirve el proyecto localmente para que el navegador cargue el JSON sin restricciones CORS:

```powershell
python -m http.server 8765 --bind 127.0.0.1
```

Abrir en el navegador: `http://127.0.0.1:8765/`

### 3. Compartir mediante túnel público (Pinggy)

Con el servidor local activo en el puerto `8765`, abrir un túnel SSH con Pinggy:

```powershell
ssh -p 443 -R0:127.0.0.1:8765 a.pinggy.io
```

> **Nota:** Si solicita contraseña, pulsa **Enter** directamente (acceso anónimo).

**Alternativas descartadas en esta red:**
- `trycloudflare.com`: presentó fallos de resolución DNS en esta red.
- `localhost.run`: aplicó límites de velocidad (*rate limiting*) en el plan gratuito.

## Licencia

Distribuido bajo licencia [MIT](LICENSE).
