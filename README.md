# Pronóstico propio para Bahía Blanca

Un pronosticador casero que arma su pronóstico con los mismos datos crudos que usan los profesionales. No copia el pronóstico de ninguna otra web.

Cada hora:

1. Baja la observación real de la estación Bahía Blanca Aero: el METAR de SAZB y, de respaldo, el archivo horario del SMN.
2. Si salió una corrida nueva, baja los modelos numéricos y se queda con el punto de grilla de la estación:
   - **SMN WRF 4 km**: bucket público `s3://smn-ar-wrf`, hora por hora hasta 72 h.
   - **ECMWF IFS** (físico) y **ECMWF AIFS** (inteligencia artificial): open data, CC BY 4.0.
   - **NOAA GFS 0.25°**: hora por hora hasta 120 h, recortado con el filtro de NOMADS.
   - **NOAA GEFS**: 21 escenarios del ensamble para calcular la probabilidad de lluvia.
3. Mezcla los modelos y le da más peso al que viene acertando en Bahía Blanca (el peso es inversamente proporcional al error cuadrático de los últimos 14 días).
4. Corrige el resultado con su propia historia:
   - Con pocos días de datos usa un sesgo móvil por plazo y hora del día.
   - Desde los 21 días prueba **XGBoost**. Lo usa sólo si en los últimos 4 días le gana al sesgo móvil.
5. Incorpora la última medición: el error de ahora se arrastra a las próximas horas y se va apagando.
6. Calcula la probabilidad de lluvia (ensamble + acuerdo entre modelos), el estado del cielo, la sensación térmica, el rango probable de temperatura y un resumen escrito.
7. Publica `forecast.json` y la app en GitHub Pages, y guarda lo que pronosticó para verificarse después ("Cómo me viene yendo").

## Ponerlo en marcha (unos 10 minutos)

1. Creá un repositorio **público** en GitHub (en los repos públicos los minutos de Actions son gratis) y subí todo este contenido.
2. En el repo, entrá a **Settings → Pages** y en *Source* elegí **GitHub Actions**.
3. Entrá a **Actions → Pronóstico horario → Run workflow** para la primera corrida. La primera tarda más porque baja todos los modelos.
4. Tu app queda en `https://TU-USUARIO.github.io/NOMBRE-DEL-REPO/`. Ese es el link para pasarle a tus amigos.

Desde ahí corre sola cada hora. El historial se guarda en la rama `data`, que se reescribe en cada corrida para que el repo no crezca.

> La comparación contra cada modelo aparece después de unos días. La corrección con XGBoost entra sola cuando hay 3 semanas de historia.

## Probar en tu compu

```bash
pip install -r requirements.txt
python -m pronostico.run                # corrida real (necesita internet)
python tools/demo_data.py --dias 30     # datos sintéticos, sin internet
python -m http.server -d docs           # abrir http://localhost:8000
```

## Ajustes

Todo está en `pronostico/config.py`: el punto de pronóstico, el horizonte, los pesos iniciales de los modelos, la cantidad de escenarios del GEFS, los umbrales de lluvia y cuánto dura el efecto de la última medición.

## Qué falta / próximos pasos

- **Radar RMA10 de Bahía Blanca**: sería lo ideal para pronosticar las próximas 2 horas (nowcasting con pySTEPS), pero sus datos crudos no son públicos. Habría que pedírselos al SMN.
- **Lluvia observada en mm**: el METAR sólo dice si llueve. Con un pluviómetro propio o datos de INTA se podría calibrar también la cantidad.
- **Calibrar la probabilidad de lluvia** contra lo que pasó, cuando haya algunos meses de historia.
- **ECMWF a 0.1°**: el IFS ya se publica a 0.1°. Para usarlo hay que poner `resol="0p1"` en `sources/ecmwf.py` (son descargas más pesadas).

## Licencias de los datos

SMN Argentina (CC BY 2.5 AR), ECMWF (CC BY 4.0, "Generado con datos de ECMWF"), NOAA (dominio público), METAR (dominio público). Es un pronóstico casero: ante alertas, seguí al SMN.

## Alertas del SMN

Cada corrida lee el feed oficial de alertas del SMN (formato CAP, https://ssl.smn.gob.ar/CAP/AR.php,
licencia CC BY 4.0) y muestra arriba de todo las que tocan Bahía Blanca o Monte Hermoso (Coronel Rosales).

## Botón "Vi aguavivas"

1. En Google Forms creá un formulario con dos preguntas de opción múltiple: **Lugar** (Monte Hermoso) y **Cantidad** (Pocas, Muchas).
2. En la pestaña Respuestas, vinculalo a una planilla. En la planilla: Archivo → Compartir → Publicar en la web → la hoja de respuestas como **CSV**. Esa URL va en `AGUAVIVAS_CSV` (pronostico/config.py).
3. En el formulario, "Obtener vínculo prellenado": de ese link salen la dirección del formulario y los `entry.NNN` de cada pregunta. Van en `AGUAVIVAS_FORM` (docs/index.html), con la URL terminada en `/formResponse`.

## Mareas (Monte Hermoso)

Se calculan con el modelo global de mareas EOT20 (DGFI-TUM, CC BY 4.0, https://doi.org/10.17882/79489)
usando pyTMD. La primera corrida baja EOT20 (~2 GB) y guarda en `data/mareas_mh.json` las mareas de
los próximos ~400 días; se recalcula sola cuando falta menos de un mes. Las alturas se pasan al cero de las tablas del SHN
sumando el nivel medio del puerto (1,94 m). Comparado con la tabla del SHN del 24/12/2026, los horarios
dan con 5 a 17 minutos de diferencia.
