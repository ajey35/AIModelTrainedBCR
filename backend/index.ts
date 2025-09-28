import express from "express";
import cors from "cors";
import bodyParser from "body-parser";
import { spawnSync } from "child_process";
import path from "path";

const app = express();
app.use(cors());
app.use(bodyParser.json());

// Prediction API
app.post("/api/predict", (req, res) => {
  const input = req.body;
  const pyScript = path.resolve("./predict.py");

  const result = spawnSync("python", [pyScript, JSON.stringify(input)], { encoding: "utf-8" });

  if (result.error) return res.status(500).json({ error: result.error.message });
  res.json({ prediction: parseFloat(result.stdout) });
});

const PORT = 3000;
app.listen(PORT, () => console.log(`Server running at http://localhost:${PORT}`));
