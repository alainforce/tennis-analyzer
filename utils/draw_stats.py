import cv2

class Visualizer:
    def __init__(self):
        # Couleurs (B, G, R)
        self.text_color = (255, 255, 255)      # Blanc
        self.header_color = (0, 255, 255)      # Jaune/Cyan
        self.bg_color = (0, 0, 0)              # Noir
        self.transparency = 0.5                # 50% transparent

    def draw_stats_dashboard(self, frame, stats_data):
        """
        Dessine le tableau de bord des statistiques en bas à droite.
        :param frame: L'image vidéo actuelle
        :param stats_data: Liste de dictionnaires contenant les stats par joueur.
                           Ex: [{'id': 1, 'shots': 12, 'last_speed': 85...}, ...]
        """
        if not stats_data:
            return frame
        
        height, width, _ = frame.shape
        
        # --- 1. Configuration de la taille et position ---
        panel_w = 400
        panel_h = 220
        margin_right = 30
        margin_bottom = 30
        
        x_start = width - panel_w - margin_right
        y_start = height - panel_h - margin_bottom
        
        # --- 2. Création du fond semi-transparent (Overlay) ---
        overlay = frame.copy()
        cv2.rectangle(overlay, (x_start, y_start), (x_start + panel_w, y_start + panel_h), self.bg_color, -1)
        # Fusionner l'overlay avec l'image originale
        cv2.addWeighted(overlay, self.transparency, frame, 1 - self.transparency, 0, frame)
        
        # --- 3. Dessin des Textes ---
        # Calcul des colonnes
        # Layout: [ Labels | Player 1 | Player 2 ]
        col_width = panel_w // 3
        
        # Configuration Police
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale_header = 0.7
        font_scale_text = 0.6
        thickness = 2
        
        # A. En-têtes (Player 1, Player 2)
        # On suppose que stats_data est trié par ID
        player_1_id = stats_data[0]['id'] if len(stats_data) > 0 else "P1"
        player_2_id = stats_data[1]['id'] if len(stats_data) > 1 else "P2"

        # Titres centrés approximativement
        cv2.putText(frame, f"Player {player_1_id}", (x_start + col_width + 10, y_start + 40), 
                    font, font_scale_header, self.header_color, thickness)
        cv2.putText(frame, f"Player {player_2_id}", (x_start + 2*col_width + 10, y_start + 40), 
                    font, font_scale_header, self.header_color, thickness)
        
        # B. Labels des lignes (à gauche)
        labels = ["Shot Speed", "Fastest", "Avg Speed", "Shot Count"]
        row_height = 40
        start_y_text = y_start + 90
        
        for i, label in enumerate(labels):
            y_pos = start_y_text + (i * row_height)
            cv2.putText(frame, label, (x_start + 15, y_pos), font, font_scale_text, self.text_color, 1)

        # C. Remplissage des données (Valeurs)
        # On affiche max 2 joueurs
        for i, player_stat in enumerate(stats_data[:2]): 
            col_x = x_start + (i + 1) * col_width + 20
            
            # Formatage des valeurs
            vals = [
                f"{player_stat['last_speed']} km/h",
                f"{player_stat['max_speed']} km/h",
                f"{player_stat['avg_speed']} km/h",
                f"{player_stat['shots']}"
            ]
            
            for j, val in enumerate(vals):
                y_pos = start_y_text + (j * row_height)
                cv2.putText(frame, val, (col_x, y_pos), font, font_scale_text, self.text_color, 2)

        return frame