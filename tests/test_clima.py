import unittest
from unittest.mock import patch
import pandas as pd
import predictor


class WeatherTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({'fecha': pd.date_range('2020-01-01', periods=200),
            'temperature_2m_max': [float(i % 30) for i in range(200)],
            'temperature_2m_min': [float(i % 20) for i in range(200)],
            'precipitation_sum': [float(i % 4) for i in range(200)]})

    def test_variables_solo_usan_dias_anteriores(self):
        rows, _ = predictor.preparar(self.data)
        target = pd.Timestamp('2020-03-01')
        self.assertEqual(rows.loc[target, 'temperature_2m_max_lag1'], self.data.loc[59, 'temperature_2m_max'])
        changed = self.data.copy()
        changed.loc[changed.fecha >= target, 'temperature_2m_max'] = 999
        after, columns = predictor.preparar(changed)
        pd.testing.assert_series_equal(rows.loc[target, columns], after.loc[target, columns])

    def test_ausencia_de_dias_recientes_impide_prediccion(self):
        self.data.loc[199, 'precipitation_sum'] = None
        with self.assertRaisesRegex(ValueError, 'Faltan datos'):
            predictor.predecir_siguiente(self.data)

    def test_siguiente_dia_y_corte_temporal(self):
        pred = predictor.predecir_siguiente(self.data)
        self.assertEqual(pred['fecha'], '2020-07-19')
        self.assertEqual(pred['ultima_fecha_datos'], '2020-07-18')
        self.assertTrue(0 <= pred['temperatura_maxima_c'] <= 29)
