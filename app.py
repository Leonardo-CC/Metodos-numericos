import sys
import os
import re
import numpy as np
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                               QHBoxLayout, QLabel, QLineEdit, QPushButton, 
                               QTableWidget, QTableWidgetItem, QHeaderView, QMessageBox, QFrame, QAbstractItemView)
from PySide6.QtGui import QColor, QFont, QIcon
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

class SistemaHibrido:
    def __init__(self, f, df=None):
        self.f = f
        self.df = df
        self.historial = []

    def resolver(self, a, b, tol=1e-6, maxiter=100):
        self.historial = []
        try:
            fa = self.f(a)
            fb = self.f(b)
            if fa * fb >= 0:
                return None, "El intervalo no garantiza una raíz (f(a)*f(b) > 0)"
        except Exception as e:
            return None, f"Error inicial: {e}"

        xactual = b 
        xanterior = a 

        for i in range(maxiter):
            metodousado = ""
            xcandidato = None

            if self.df is not None:
                try:
                    derivada = self.df(xactual)
                    if abs(derivada) > 1e-12:
                        xcandidato = xactual - self.f(xactual) / derivada
                        metodousado = "Newton-Raphson"
                except: 
                    pass 
            
            if xcandidato is None:
                try:
                    deltaf = self.f(xactual) - self.f(xanterior)
                    if abs(deltaf) > 1e-12:
                        xcandidato = xactual - self.f(xactual) * (xactual - xanterior) / deltaf
                        metodousado = "Secante"
                    else: 
                        xcandidato = float('inf')
                except: 
                    xcandidato = float('inf')

            fallback = False
            if xcandidato is None or np.isinf(xcandidato) or np.isnan(xcandidato):
                fallback = True
            elif xcandidato < min(a, b) or xcandidato > max(a, b):
                fallback = True
                
            if fallback:
                fa = self.f(a)
                fb = self.f(b)
                if abs(fa - fb) > 1e-12:
                    xfalsa = b - fb * (a - b) / (fa - fb)
                    if min(a,b) <= xfalsa <= max(a,b):
                        xcandidato = xfalsa
                        metodousado = "Falsa Posición"
                    else:
                        xcandidato = (a + b) / 2
                        metodousado = "Bisección"
                else:
                    xcandidato = (a + b) / 2
                    metodousado = "Bisección"

            try: 
                valf = self.f(xcandidato)
            except: 
                xcandidato = (a + b) / 2
                valf = self.f(xcandidato)
                metodousado = "Bisección"

            self.historial.append([i+1, metodousado, xcandidato, abs(valf)])
            if abs(valf) < tol: 
                return xcandidato, "Convergencia Exitosa"

            if self.f(a) * valf < 0: 
                b = xcandidato
            else: 
                a = xcandidato
            xanterior = xactual
            xactual = xcandidato

        return xactual, "Iteraciones máximas alcanzadas"

class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = fig.add_subplot(111)
        super(MplCanvas, self).__init__(fig)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sistema Híbrido")
        self.resize(1200, 750)
        
        try:
            ruta_icono = resource_path("icono.ico")
            self.setWindowIcon(QIcon(ruta_icono)) 
        except: 
            pass

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout_principal = QHBoxLayout(main_widget)

        panel_izq = QFrame()
        panel_izq.setFrameShape(QFrame.StyledPanel)
        layout_izq = QVBoxLayout(panel_izq)
        layout_izq.setSpacing(10)

        lbl_titulo = QLabel("Configuración del Solucionador")
        lbl_titulo.setFont(QFont("Arial", 14, QFont.Bold))
        layout_izq.addWidget(lbl_titulo)

        layout_izq.addWidget(QLabel("Función f(x):"))
        self.txt_funcion = QLineEdit("") 
        layout_izq.addWidget(self.txt_funcion)

        layout_izq.addWidget(QLabel("Derivada f'(x) [Opcional]:"))
        self.txt_derivada = QLineEdit("") 
        layout_izq.addWidget(self.txt_derivada)

        layout_intervalo = QHBoxLayout()
        self.txt_a = QLineEdit("")
        self.txt_b = QLineEdit("")
        layout_intervalo.addWidget(QLabel("a:"))
        layout_intervalo.addWidget(self.txt_a)
        layout_intervalo.addWidget(QLabel("b:"))
        layout_intervalo.addWidget(self.txt_b)
        layout_izq.addLayout(layout_intervalo)

        self.btn_calcular = QPushButton("Resolver Ecuación")
        self.btn_calcular.setStyleSheet("background-color: #007bff; color: white; padding: 10px; font-weight: bold;")
        self.btn_calcular.clicked.connect(self.ejecutar_solver)
        layout_izq.addWidget(self.btn_calcular)

        self.tabla = QTableWidget()
        self.tabla.setColumnCount(4)
        self.tabla.setHorizontalHeaderLabels(["Iteración", "Método", "X Resultante", "Error"])
        self.tabla.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tabla.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tabla.cellClicked.connect(self.al_clic_tabla) 
        self.tabla.setStyleSheet("""
            QTableWidget::item:selected {
                background-color: #e0e0e0;
                color: black;
                border: 1px solid #a0a0a0;
            }
        """)
        layout_izq.addWidget(self.tabla)

        self.lbl_resultado = QLabel("Resultado: Pendiente")
        self.lbl_resultado.setFont(QFont("Arial", 12))
        self.lbl_resultado.setStyleSheet("color: green;")
        layout_izq.addWidget(self.lbl_resultado)

        panel_der = QFrame()
        layout_der = QVBoxLayout(panel_der)
        self.canvas = MplCanvas(self, width=5, height=4, dpi=100)
        self.toolbar = NavigationToolbar(self.canvas, self)
        
        self.canvas.mpl_connect('scroll_event', self.zoom_con_rueda) 
        self.canvas.mpl_connect('pick_event', self.al_clic_grafico)  
        
        layout_der.addWidget(self.toolbar)
        layout_der.addWidget(self.canvas)

        layout_principal.addWidget(panel_izq, 40)
        layout_principal.addWidget(panel_der, 60)

        self.datos_historial = [] 
        self.marcador_seleccion = None 

    def parse_func(self, str_func):
        if not str_func.strip(): 
            return None
        
        str_func = str_func.lower() 
        str_func = str_func.replace("^", "**")      
        str_func = str_func.replace("sen", "sin")   
        str_func = str_func.replace("tg", "tan")    
        str_func = str_func.replace("ln", "log")    
        str_func = str_func.replace("raiz", "sqrt") 

        str_func = re.sub(r'(\d)([a-z])', r'\1*\2', str_func)
        str_func = re.sub(r'(\d)(\()', r'\1*\2', str_func)
        str_func = re.sub(r'(\))([a-z])', r'\1*\2', str_func)
        str_func = re.sub(r'(\))(\()', r'\1*\2', str_func)

        contexto = {
            "x": 0, 
            "sin": np.sin, "cos": np.cos, "tan": np.tan,
            "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
            "exp": np.exp, "log": np.log, "log10": np.log10, 
            "sqrt": np.sqrt, "abs": np.abs, 
            "pi": np.pi, "e": np.e, "np": np
        }
        
        try:
            eval(str_func, contexto)
            return lambda x: eval(str_func, {**contexto, "x": x})
        except:
            return None

    def ejecutar_solver(self):
        str_f = self.txt_funcion.text()
        str_df = self.txt_derivada.text()
        try:
            a = float(self.txt_a.text())
            b = float(self.txt_b.text())
        except:
            QMessageBox.warning(self, "Error", "a y b deben ser números.")
            return

        f = self.parse_func(str_f)
        df = self.parse_func(str_df)

        if f is None:
            QMessageBox.warning(self, "Error", "Función inválida.")
            return

        solver = SistemaHibrido(f, df)
        raiz, mensaje = solver.resolver(a, b)

        if raiz is None:
            QMessageBox.critical(self, "Error", mensaje)
            return

        self.lbl_resultado.setText(f"Raíz encontrada: {raiz:.8f}")
        self.datos_historial = solver.historial
        self.llenar_tabla(solver.historial)
        self.graficar(f, a, b, raiz, solver.historial)

    def llenar_tabla(self, historial):
        self.tabla.setRowCount(0)
        for i, row_data in enumerate(historial):
            self.tabla.insertRow(i)
            self.tabla.setItem(i, 0, QTableWidgetItem(str(row_data[0])))
            
            nombre_metodo = row_data[1]
            item_metodo = QTableWidgetItem(nombre_metodo)
            if any(x in nombre_metodo for x in ["Newton", "Secante"]):
                item_metodo.setBackground(QColor("#ccffcc")) 
            elif any(x in nombre_metodo for x in ["Fallback", "Final", "Emergencia", "Bisección", "Falsa"]):
                item_metodo.setBackground(QColor("#ffcccc")) 
            
            self.tabla.setItem(i, 1, item_metodo)
            self.tabla.setItem(i, 2, QTableWidgetItem(f"{row_data[2]:.8f}"))
            self.tabla.setItem(i, 3, QTableWidgetItem(f"{row_data[3]:.2e}"))

    def graficar(self, f, a, b, raiz, historial):
        self.canvas.axes.cla()
        margen = abs(b - a) * 0.5 if abs(b-a) > 0 else 1
        x_min, x_max = min(a,b) - margen, max(a,b) + margen
        if "log" in self.txt_funcion.text(): 
            x_min = max(1e-3, x_min)
            
        x = np.linspace(x_min, x_max, 2000) 
        y = []
        for val in x:
            try: y.append(f(val))
            except: y.append(np.nan)

        self.canvas.axes.plot(x, y, 'b-', label='f(x)', alpha=0.6)
        self.canvas.axes.axhline(0, color='black', linewidth=1)
        
        xs_hist = [h[2] for h in historial]
        ys_hist = []
        for val in xs_hist:
            try: ys_hist.append(f(val))
            except: ys_hist.append(0)

        self.scatter_puntos = self.canvas.axes.scatter(xs_hist, ys_hist, c='green', marker='x', s=50, label='Iteraciones', picker=5)
        self.canvas.axes.plot(raiz, f(raiz), 'ro', markersize=8, label='Raíz Final', picker=5)

        self.marcador_seleccion, = self.canvas.axes.plot([], [], 'o', color='gold', markersize=12, markeredgecolor='black', alpha=0.8, visible=False)

        self.canvas.axes.grid(True)
        self.canvas.axes.legend()
        self.canvas.axes.set_title("Convergencia")
        self.canvas.draw()

    def zoom_con_rueda(self, event):
        base_scale = 1.2
        ax = self.canvas.axes
        if event.inaxes != ax: 
            return

        if event.button == 'up':
            scale_factor = 1/base_scale
        elif event.button == 'down':
            scale_factor = base_scale
        else:
            scale_factor = 1

        x_min, x_max = ax.get_xlim()
        y_min, y_max = ax.get_ylim()

        x_mouse = event.xdata
        y_mouse = event.ydata

        new_width = (x_max - x_min) * scale_factor
        new_height = (y_max - y_min) * scale_factor

        rel_x = (x_max - x_mouse) / (x_max - x_min)
        rel_y = (y_max - y_mouse) / (y_max - y_min)

        ax.set_xlim([x_mouse - new_width * (1-rel_x), x_mouse + new_width * rel_x])
        ax.set_ylim([y_mouse - new_height * (1-rel_y), y_mouse + new_height * rel_y])
        
        self.canvas.draw()

    def al_clic_tabla(self, row, column):
        if not self.datos_historial: 
            return
        
        try:
            x_val = self.datos_historial[row][2]
            str_f = self.txt_funcion.text()
            f = self.parse_func(str_f)
            y_val = f(x_val)

            self.marcador_seleccion.set_data([x_val], [y_val])
            self.marcador_seleccion.set_visible(True)
            self.canvas.draw()
        except: 
            pass

    def al_clic_grafico(self, event):
        ind = event.ind
        if len(ind) > 0:
            indice_punto = ind[0] 
            
            if indice_punto < self.tabla.rowCount():
                self.tabla.selectRow(indice_punto) 
                self.al_clic_tabla(indice_punto, 0) 
                
                self.tabla.scrollToItem(self.tabla.item(indice_punto, 0))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())