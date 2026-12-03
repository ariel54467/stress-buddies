import type { MetadataRoute } from "next";

// "Add to Home Screen" on a phone opens the app full screen, like a native app
export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "Stress Buddies",
    short_name: "Buddies",
    description: "A study buddy that reads your lecture notes, quizzes you, and knows what you're about to forget.",
    start_url: "/",
    display: "standalone",
    background_color: "#f6f5fb",
    theme_color: "#6a4ce2",
    icons: [
      { src: "/icon.png", sizes: "512x512", type: "image/png", purpose: "any" },
      { src: "/apple-icon.png", sizes: "180x180", type: "image/png" },
    ],
  };
}
