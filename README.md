# Aproximación a MaxEnt

Material didáctico para entender **cómo funciona MaxEnt** y, en particular, la **regularización ℓ₁**: cuánto debe "creerle" el modelo a una muestra pequeña de presencias. Sigue la sección 2.1 de Phillips, Anderson y Schapire (2006) y la cuenta paso a paso, primero con una distribución de juguete y después con un ejemplo (15 presencias en 1600 píxeles).

📖 **[Guía rápida en línea](https://molinasha.github.io/aproximacion-a-maxent/)**: todo en una página, con el explicador y el video incrustados.

Hay dos formatos con los mismos números, el mismo modelo y la misma semilla:

| Pieza | Qué es | Dónde |
|---|---|---|
| **Explicador interactivo** | Una página en el navegador; mueves controles y ves cambiar la distribución, la entropía y la *log loss* | [`explicador/index.html`](explicador/index.html) · [verlo en línea](https://molinasha.github.io/aproximacion-a-maxent/explicador/) |
| **Animación** | Video de 7 pasos hecho con Manim | [`video/regularizacion_maxent.mp4`](video/regularizacion_maxent.mp4) · código en [`manim/`](manim/) |

![Explicador, paso 5: dualidad convexa](img/explicador_paso5.png)

## La idea en cinco pasos

1. **Entropía.** MaxEnt estima una distribución $\hat{\pi}$ sobre los píxeles del área de estudio. La entropía de Shannon mide qué tan pareja es:
   $$H(\hat{\pi}) = -\sum_{x \in X} \hat{\pi}(x)\,\ln \hat{\pi}(x)$$
   Máxima entropía no significa máxima dispersión, sino **máxima equitatividad**: lo que no se impone, se reparte de forma uniforme.

2. **Lo que sí sabemos.** Las *features* $f_j$ son funciones de las variables ambientales. De las presencias $x_1,\dots,x_m$ conocemos su promedio:
   $$\tilde{\pi}[f_j] = \frac{1}{m}\sum_{i=1}^{m} f_j(x_i)$$

3. **El principio.** Se busca la distribución más uniforme que cumpla $\hat{\pi}[f_j] = \tilde{\pi}[f_j]$ para cada *feature*, y ninguna restricción más.

4. **Dualidad convexa.** La solución es única y tiene forma de Gibbs, $q_\lambda(x) = e^{\lambda \cdot f(x)} / Z_\lambda$. Es la de máxima verosimilitud dentro de esa familia, es decir, la que minimiza la *log loss*:
   $$\tilde{\pi}[-\ln q_\lambda] = \ln Z_\lambda - \frac{1}{m}\sum_{i=1}^{m} \lambda \cdot f(x_i)$$

5. **Regularización ℓ₁.** Con pocas presencias, la media de la muestra no es la verdadera, así que la igualdad se relaja: $|\hat{\pi}[f_j] - \tilde{\pi}[f_j]| \le \beta_j$. En el problema dual eso se convierte en una penalización a los pesos grandes, la misma del *lasso*:
   $$\tilde{\pi}[-\ln q_\lambda] + \sum_j \beta_j\,|\lambda_j|$$
   Con $\beta$ pequeño el modelo se ajusta de más a la muestra; con $\beta$ grande vuelve a la distribución uniforme. El explicador deja mover $\beta$ y ver ese punto medio.

![Fotograma de la animación](img/video_fotograma.jpg)

## Reproducir la animación

```bash
cd manim
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
manim -pql regularizacion_maxent.py Paso1          # vista rápida de un paso
manim -qh  regularizacion_maxent.py Paso1 Paso2 Paso3 Paso4 Paso5 Paso6 Paso7
```

Manim necesita además LaTeX y FFmpeg instalados en el sistema ([guía de instalación](https://docs.manim.community/en/stable/installation.html)).

## Referencia

Phillips, S. J., Anderson, R. P. y Schapire, R. E. (2006). Maximum entropy modeling of species geographic distributions. *Ecological Modelling*, 190(3–4), 231–259. https://doi.org/10.1016/j.ecolmodel.2005.03.026

## Autor

W. Rodrigo Molina-Soto · biólogo, Guatemala. Hecho a partir de mis notas de lectura del artículo, con ayuda de Claude para el código.
