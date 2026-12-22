module.exports = {
  apps: [
    {
      name: "cctv-monitor",
      script: "./server.js",
      cwd: "/home/agusfaudin/cctv-monitor",
      instances: 1,
      exec_mode: "fork",
      autorestart: true,
      watch: false,
      max_memory_restart: "300M",
      env: {
        NODE_ENV: "production",
        PORT: 3456
      }
    }
  ]
};
