"""Dashboard peringatan dini kekeringan (Streamlit)."""
from pathlib import Path

import folium
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
COLORS = {"Normal": "#BDBDBD", "Waspada": "#FFE082", "Siaga": "#F9A825",
          "Awas": "#8D4E00"}
ACTIONS = {"Normal": "Ikuti kalender tanam",
           "Waspada": "Periksa saluran dan simpanan air",
           "Siaga": "Atur giliran air, siapkan pompa",
           "Awas": "Kerahkan pompa, dahulukan petak hampir panen"}

LAND_COVER = (
    "https://planetarycomputer.microsoft.com/api/data/v1/item/tiles/"
    "WebMercatorQuad/{z}/{x}/{y}@1x?collection=esa-worldcover"
    "&item=ESA_WorldCover_10m_2021_v200_S09E111&assets=map"
    "&colormap_name=esa-worldcover")


def area(value):
    """Luas dengan titik sebagai pemisah ribuan."""
    return f"{value:,.0f} ha".replace(",", ".")


def status_map(rows, half=0.0225):
    """Interactive map with one coloured square per region."""
    chart = folium.Map([rows.lat.mean(), rows.lon.mean()], zoom_start=10)
    chart.fit_bounds([[rows.lat.min(), rows.lon.min()],
                      [rows.lat.max(), rows.lon.max()]])
    folium.TileLayer(LAND_COVER, attr="ESA WorldCover 2021", opacity=0.3,
                     name="Tutupan lahan", overlay=True).add_to(chart)
    for r in rows.itertuples():
        folium.Rectangle(
            [[r.lat - half, r.lon - half], [r.lat + half, r.lon + half]],
            weight=0.5, color="#1A1A1A", fill=True, fill_opacity=0.8,
            fill_color=COLORS[r.status],
            tooltip=f"{r.status}, peluang {r.chance:.0%}",
            popup=f"{ACTIONS[r.status]}. Lahan {area(r.fields_ha)}",
        ).add_to(chart)
    folium.LayerControl().add_to(chart)
    return chart


def main():
    st.set_page_config("Peringatan Dini Kekeringan", layout="wide")
    status = pd.read_csv(DATA / "status.csv")
    st.title("Peringatan Dini Kekeringan")
    st.caption("Jumlah wilayah 5 km dan luas lahannya di Blora, Tuban, "
               "dan Bojonegoro")
    months = sorted(status.month.unique(), reverse=True)
    month = st.sidebar.selectbox("Bulan yang diprediksi", months)
    wanted = st.sidebar.multiselect("Status", list(COLORS), list(COLORS))
    rows = status[(status.month == month) & status.status.isin(wanted)]
    for box, name in zip(st.columns(4), COLORS):
        part = rows[rows.status == name]
        box.metric(name, len(part), area(part.fields_ha.sum()),
                   delta_color="off", delta_arrow="off")
    left, right = st.columns([1, 1])
    with left:
        st.iframe(status_map(rows).get_root().render(), height=470)
    table = rows.sort_values("priority", ascending=False).head(15)
    table = table.round({"lat": 2, "lon": 2}).assign(
        peluang=(100 * table.chance).round(),
        tindakan=table.status.map(ACTIONS))
    right.subheader("Prioritas kunjungan")
    right.dataframe(table[["status", "peluang", "tindakan", "lat", "lon"]],
                    hide_index=True)
    right.download_button("Unduh daftar lengkap", rows.to_csv(index=False),
                          f"prioritas_{month}.csv")
    st.caption("Prediksi model, bukan pengamatan. Periksa keadaan lapangan "
               "sebelum bertindak.")


if __name__ == "__main__":
    main()
