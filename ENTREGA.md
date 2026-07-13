# Agente Overcooked-AI

Jose Antonio Barrenechea Merino

## Entrega

Un solo archivo: `policies/template.py`, con la clase `StudentAgent`.

No importa nada del resto del repositorio, no usa pesos entrenados ni archivos
de datos. Sus unicas dependencias son numpy y overcooked_ai_py, que el arnes ya
necesita. El mismo agente juega los seis escenarios sin modificaciones.

## Ejecucion

Con el arnes tal como viene:

    python -m src.evaluate --config configs/evaluate.yaml

El archivo `configs/evaluate.yaml` ya apunta a `policies/template.py`. Para
cambiar de escenario basta editar `environment.layout_name` (o `layout_file`) y
`policies.agent_1`. El agente no se toca.

Para correr todos los escenarios y ver el puntaje segun la formula del curso:

    python -m scripts.run_scenarios

Para ver una partida en ventana:

    python -m src.run_game --config configs/play_scenario4.yaml

## Enfoque

Agente basado en reglas y planificacion. No usa aprendizaje.

**Seleccion de tarea.** En cada paso elige que hacer segun lo que lleva en la
mano y el estado de las ollas: entregar sopa, recoger sopa lista, poner
ingrediente, arrancar la coccion, buscar plato, buscar ingrediente. Es una
politica greedy sobre la secuencia de preparacion.

**Navegacion.** Una vez elegido el objetivo, calcula el camino mas corto con
BFS sobre el grid. En un grid de coste uniforme BFS ya devuelve el camino
optimo; A* con heuristica Manhattan daria el mismo camino expandiendo menos
nodos, lo que no aporta nada aqui: el peor tiempo de decision medido es 0.28 ms
contra un presupuesto de 100 ms.

**Reconstruccion del mapa.** El arnes entrega una observacion featurizada (un
vector de 96 numeros) que no contiene el grid. Sin embargo si contiene la
posicion absoluta del jugador, los cuatro bits de pared adyacentes, y los
desplazamientos (dx, dy) hacia cada elemento cercano. Como `posicion + delta` es
la coordenada absoluta de ese elemento, el agente va reconstruyendo el mapa del
layout paso a paso mientras juega, y planifica sobre ese mapa en vez de moverse
a ciegas. Esto es lo que le permite entrar a un layout que nunca vio (escenarios
4, 5 y 6) sin ningun ajuste.

**Recetas.** El agente lee los pedidos reales del layout en vez de asumir sopa
de tres cebollas. Esto resulto ser critico: en `counter_circuit` los unicos
pedidos validos son mezclas con tomate, de modo que una sopa de tres cebollas se
entrega, se registra como entrega, y vale cero. El baseline `greedy_full_task`
que provee el curso tiene ese problema porque esta fijado a un solo ingrediente.
Ademas, como el puntaje es `10000 * sopas`, el valor monetario de la receta es
irrelevante y lo que conviene es la receta valida mas rapida, no la mas cara.

**Robustez ante el companero.** El agente detecta cuando intento moverse y no se
movio (bloqueo real), cede el paso unos pasos y, si el bloqueo persiste, rompe
el empate. No replanifica esquivando al companero en cada turno, porque hacerlo
contra un obstaculo movil provoca oscilaciones en las que el agente deshace sus
propios movimientos.

`act()` nunca lanza excepciones: ante cualquier error devuelve la accion "stay".

## Resultados

Promedio de 3 seeds, horizon 400, evaluando ambos roles (agent_0 y agent_1).
El companero "sticky" repite su accion anterior con probabilidad 0.25.

| Escenario | Layout | Companero | Sopas | Peor caso | Score | Minimo pedido |
|---|---|---|---|---|---|---|
| 1 | asymmetric_advantages | greedy_full_task | 13.5 | 10 | 135 515 | 1 |
| 2 | coordination_ring | greedy + sticky | 5.3 | 1 | 55 699 | 2 |
| 3 | counter_circuit | greedy + sticky + random | 5.8 | 4 | 59 043 | 2 |
| 4 | scenario_4 | random_motion | 10.8 | 10 | 108 879 | 1 |

Cero timeouts y cero acciones invalidas en todas las corridas, es decir sin
penalizacion. Todas las sopas entregadas corresponden a pedidos validos
(recompensa mayor que cero).

Reproducible con `python -m scripts.run_scenarios`.

## Limitaciones

La observacion featurizada no contiene los pedidos del layout. Cuando el agente
solo dispone de ese vector, los infiere: la presencia de un dispensador de
tomate indica que el layout admite mezclas. La regla se verifico contra los 45
layouts del paquete (todos los que carecen de dispensador de tomate aceptan la
sopa de tres cebollas), pero sigue siendo una inferencia y no una lectura
directa.

Los layouts que obligan a pasar ingredientes por encima de un mostrador
(`forced_coordination`, `small_corridor`) siguen dando resultados bajos.

En `coordination_ring` hay una corrida que entrega una sola sopa frente a un
promedio de 5.3. La causa es el companero sticky: al repetir un `interact`
arranca la coccion de una olla incompleta, y esa sopa de una o dos cebollas no
corresponde a ningun pedido valido en ese layout.
