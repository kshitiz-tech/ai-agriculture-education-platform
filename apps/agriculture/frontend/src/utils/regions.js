export const severityColors = {
  low: "#f6c453",
  incipient: "#f28b45",
  moderate: "#e84b3c",
  severe: "#a72831",
};

export function polygonPoints(coordinates) {
  return coordinates.map(({ x, y }) => `${x},${y}`).join(" ");
}

export function affectedPercentage(clusters, width, height) {
  if (!clusters.length || !width || !height) return 0;

  const pixels = clusters.reduce((sum, cluster) => {
    const xs = cluster.coordinates.map(({ x }) => x);
    const ys = cluster.coordinates.map(({ y }) => y);
    return sum + (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys));
  }, 0);

  return Math.min(100, (pixels / (width * height)) * 100);
}
