import { useEffect, useRef } from "react";
import * as Cesium from "cesium";
import "cesium/Build/Cesium/Widgets/widgets.css";
import type { Config, Frame } from "../types";

const ION_TOKEN = import.meta.env.VITE_CESIUM_ION_TOKEN as string | undefined;
const TRAIL_POINTS = 90; // ~9 s at 10 Hz

interface Props {
  config: Config | null;
  frame: Frame | null;
}

/** 3D globe: sensor site and the SIMULATED drone with a short trail.
 *  No ion token -> OpenStreetMap imagery on the plain ellipsoid.
 *  Token set     -> Cesium World Terrain + OSM 3D buildings. */
export function Globe({ config, frame }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<Cesium.Viewer | null>(null);
  const groundRef = useRef(0); // terrain height at the site (0 on the ellipsoid)
  const trail = useRef<Cesium.Cartesian3[]>([]);
  const drone = useRef<Cesium.Entity | null>(null);

  // Create the viewer once.
  useEffect(() => {
    if (!host.current) return;
    if (ION_TOKEN) Cesium.Ion.defaultAccessToken = ION_TOKEN;

    const osm = new Cesium.ImageryLayer(
      new Cesium.OpenStreetMapImageryProvider({ url: "https://tile.openstreetmap.org/" }),
    );
    // Dim and desaturate the street map so the overlays carry the contrast.
    osm.brightness = 0.55;
    osm.saturation = 0.15;
    osm.contrast = 1.25;

    const viewer = new Cesium.Viewer(host.current, {
      baseLayer: osm,
      terrainProvider: new Cesium.EllipsoidTerrainProvider(),
      baseLayerPicker: false,
      geocoder: false, // the default geocoder needs ion
      homeButton: false,
      sceneModePicker: false,
      navigationHelpButton: false,
      animation: false,
      timeline: false,
      fullscreenButton: false,
      infoBox: false,
      selectionIndicator: false,
    });
    viewer.scene.backgroundColor = Cesium.Color.BLACK;
    viewer.scene.globe.baseColor = Cesium.Color.BLACK;
    viewerRef.current = viewer;

    if (ION_TOKEN) {
      Cesium.createWorldTerrainAsync().then((terrain) => {
        if (viewer.isDestroyed()) return;
        viewer.terrainProvider = terrain;
      });
      Cesium.createOsmBuildingsAsync().then((buildings) => {
        if (!viewer.isDestroyed()) viewer.scene.primitives.add(buildings);
      });
    }

    return () => {
      viewer.destroy();
      viewerRef.current = null;
      drone.current = null;
      trail.current = [];
    };
  }, []);

  // Place the sensor and the drone entities once the site is known.
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || !config) return;
    const { lat, lon } = config.site;
    let cancelled = false;

    const place = (ground: number) => {
      if (cancelled || viewer.isDestroyed()) return;
      groundRef.current = ground;
      viewer.entities.removeAll();
      trail.current = [];

      viewer.entities.add({
        position: Cesium.Cartesian3.fromDegrees(lon, lat, ground),
        point: { pixelSize: 10, color: Cesium.Color.WHITE, outlineColor: Cesium.Color.BLACK, outlineWidth: 2 },
        label: {
          text: `SENSOR SITE\n${lat.toFixed(4)}°, ${lon.toFixed(4)}°`,
          font: "600 13px 'IBM Plex Mono', ui-monospace, monospace",
          fillColor: Cesium.Color.WHITE,
          showBackground: true,
          backgroundColor: Cesium.Color.BLACK.withAlpha(0.7),
          pixelOffset: new Cesium.Cartesian2(0, -28),
          verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
        },
      });

      const amber = Cesium.Color.fromCssColorString("#f5a524");
      drone.current = viewer.entities.add({
        position: new Cesium.ConstantPositionProperty(Cesium.Cartesian3.fromDegrees(lon, lat, ground)),
        point: { pixelSize: 11, color: amber, outlineColor: Cesium.Color.BLACK, outlineWidth: 2 },
        label: {
          text: "SIMULATED DRONE\nsim truth — not an estimate",
          font: "600 12px 'IBM Plex Mono', ui-monospace, monospace",
          fillColor: amber,
          showBackground: true,
          backgroundColor: Cesium.Color.BLACK.withAlpha(0.7),
          pixelOffset: new Cesium.Cartesian2(0, -26),
          verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
        },
      });
      viewer.entities.add({
        polyline: {
          positions: new Cesium.CallbackProperty(() => trail.current, false),
          width: 2,
          material: amber.withAlpha(0.6),
        },
      });

      viewer.camera.flyTo({
        destination: Cesium.Cartesian3.fromDegrees(lon, lat - 0.05, ground + 4200),
        orientation: { heading: 0, pitch: Cesium.Math.toRadians(-38), roll: 0 },
        duration: 1.5,
      });
    };

    if (ION_TOKEN) {
      // Heights from the API are above mean sea level; anchor them to the
      // terrain height at the site so the drone sits at the right height AGL.
      Cesium.createWorldTerrainAsync()
        .then((t) => Cesium.sampleTerrainMostDetailed(t, [Cesium.Cartographic.fromDegrees(lon, lat)]))
        .then(([c]) => place(c.height ?? 0))
        .catch(() => place(0));
    } else {
      place(0);
    }
    return () => {
      cancelled = true;
    };
  }, [config]);

  // Move the drone on every frame.
  useEffect(() => {
    if (!frame || !config || !drone.current) return;
    const p = frame.sim_truth_position;
    const height = groundRef.current + (p.alt_m - config.site.alt_m);
    const pos = Cesium.Cartesian3.fromDegrees(p.lon, p.lat, height);
    (drone.current.position as Cesium.ConstantPositionProperty).setValue(pos);
    trail.current = [...trail.current, pos].slice(-TRAIL_POINTS);
  }, [frame, config]);

  return (
    <div className="globe">
      <div ref={host} className="globe-canvas" />
      <div className="globe-note">
        <span className="tag tag-amber">SIMULATED</span>
        Drone track is simulator ground truth shown for orientation. It is not detected
        or located by the RF pipeline (geolocation arrives in a later phase).
      </div>
      <div className="globe-mode">{ION_TOKEN ? "World terrain · OSM buildings" : "OSM imagery · ellipsoid"}</div>
    </div>
  );
}
